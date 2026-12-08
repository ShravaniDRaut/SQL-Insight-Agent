"""
Local Model Context Protocol (MCP) Server exposing secure, read-only SQL tools.

Uses the official MCP Python SDK (`mcp.server.MCPServer`) over `stdio` transport.
All application logs go to `stderr` so `stdout` stays clean for JSON-RPC frames.

Exposed MCP Tools:
  1. `get_database_schema()`               - Discover tables, columns, PKs, FKs, row counts
  2. `get_table_details(table_name, ...)`  - Inspect one table + sample rows
  3. `run_sql_query(query)`                - Validate (via sqlglot AST) and run a read-only SELECT

Security boundaries:
  - No filesystem, shell, or database administration tools are exposed.
  - Every SQL query is validated by `utils.sql_validator.validate_read_only_sql`
    BEFORE touching the database, and executed with read-only credentials + row cap + timeout.

Usage:
    # Normal production mode (connects to MySQL configured in .env)
    python server.py

    # Built-in sample mode (in-memory seeded SQLite for local testing without MySQL)
    python server.py --in-memory-sample
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from config import configure_logging, get_settings
from database import DatabaseManager
from utils.sql_validator import validate_read_only_sql

logger = configure_logging()

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _create_in_memory_sample_db() -> DatabaseManager:
    """
    Build an isolated in-memory SQLite mirror of `sql_insight_db` seeded with
    our deterministic sample data. Used ONLY when `--in-memory-sample` is passed
    for local MCP testing without requiring a running MySQL service.
    """
    seed_path = Path(__file__).resolve().parent / "database" / "seed_data.py"
    spec = importlib.util.spec_from_file_location("seed_data_runtime", seed_path)
    if not spec or not spec.loader:
        raise RuntimeError("Could not locate database/seed_data.py")
    seed_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed_module)

    engine = create_engine(
        "sqlite:///:memory:",
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    customer_name VARCHAR(120) NOT NULL,
                    city VARCHAR(100) NOT NULL,
                    registration_date DATE NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name VARCHAR(150) NOT NULL,
                    category VARCHAR(80) NOT NULL,
                    price DECIMAL(10, 2) NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    quantity INTEGER NOT NULL,
                    order_date DATE NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                )
                """
            )
        )

        customers, products, orders = seed_module.generate_sample_data()
        conn.execute(
            text(
                """
                INSERT INTO customers (customer_id, customer_name, city, registration_date)
                VALUES (:customer_id, :customer_name, :city, :registration_date)
                """
            ),
            [{**c, "registration_date": c["registration_date"].isoformat()} for c in customers],
        )
        conn.execute(
            text(
                """
                INSERT INTO products (product_id, product_name, category, price)
                VALUES (:product_id, :product_name, :category, :price)
                """
            ),
            [{**p, "price": float(p["price"])} for p in products],
        )
        conn.execute(
            text(
                """
                INSERT INTO orders (order_id, customer_id, product_id, quantity, order_date)
                VALUES (:order_id, :customer_id, :product_id, :quantity, :order_date)
                """
            ),
            [{**o, "order_date": o["order_date"].isoformat()} for o in orders],
        )

    settings = get_settings()
    return DatabaseManager(settings=settings, engine=engine)


def create_mcp_server(db_manager: DatabaseManager | None = None) -> MCPServer:
    """Create and configure the read-only SQL Insight MCP server."""
    settings = get_settings()
    db = db_manager if db_manager is not None else DatabaseManager(settings=settings)

    mcp = MCPServer(
        name="sql-insight-mcp-server",
        instructions=(
            "Read-only SQL analytics server for `sql_insight_db`. "
            "Always inspect the schema with `get_database_schema` or `get_table_details` "
            "before writing SQL, and execute only single read-only SELECT queries via `run_sql_query`."
        ),
    )

    @mcp.tool(
        name="get_database_schema",
        description=(
            "Inspect the database schema: returns every table name, row count, "
            "column names and data types, primary keys, and foreign key relationships."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_database_schema() -> dict[str, Any]:
        """Return full database schema metadata."""
        logger.info("MCP tool invoked: get_database_schema()")
        return db.get_database_schema()

    @mcp.tool(
        name="get_table_details",
        description=(
            "Inspect a specific database table: returns its columns, data types, "
            "primary/foreign keys, indexes, row count, and sample rows."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def get_table_details(table_name: str, sample_limit: int = 5) -> dict[str, Any]:
        """Return metadata and sample rows for a single table."""
        logger.info("MCP tool invoked: get_table_details(table_name=%r)", table_name)
        return db.get_table_details(table_name=table_name, sample_limit=sample_limit)

    @mcp.tool(
        name="run_sql_query",
        description=(
            "Validate and execute a single read-only SQL SELECT query (CTEs and JOINs supported). "
            "Modifying statements (INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE) and "
            "multi-statement queries are strictly rejected. Results are automatically row-capped."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
    )
    def run_sql_query(query: str) -> dict[str, Any]:
        """Validate SQL via AST parser and execute against the read-only database."""
        logger.info("MCP tool invoked: run_sql_query()")
        target_dialect = "sqlite" if db.dialect_name == "sqlite" else "mysql"

        validation = validate_read_only_sql(
            query=query,
            max_rows=db.settings.max_query_rows,
            dialect=target_dialect,
        )
        if not validation.is_valid:
            logger.warning("SQL validation rejected query: %s", validation.error)
            return {
                "success": False,
                "blocked": True,
                "error": validation.error,
                "query": query,
            }

        return db.execute_read_only_query(
            query=validation.normalized_sql,
            max_rows=db.settings.max_query_rows,
            timeout_seconds=db.settings.query_timeout_seconds,
        )

    return mcp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Claude-Connected SQL Insight MCP server over stdio."
    )
    parser.add_argument(
        "--in-memory-sample",
        action="store_true",
        help="Serve an in-memory seeded sample database (for local MCP testing without MySQL).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.in_memory_sample:
        logger.info("Starting SQL Insight MCP server in --in-memory-sample mode (stdio).")
        db_manager = _create_in_memory_sample_db()
    else:
        logger.info("Starting SQL Insight MCP server connected to MySQL (stdio).")
        db_manager = DatabaseManager()

    mcp_server = create_mcp_server(db_manager=db_manager)
    try:
        mcp_server.run(transport="stdio")
    finally:
        db_manager.close()


if __name__ == "__main__":
    main()
