"""
Database connectivity and schema-inspection layer using SQLAlchemy + PyMySQL.

All application queries run through `DatabaseManager`, which:
- Connects to MySQL using the dedicated read-only credentials from `.env`
- Inspects tables, columns, primary keys, and foreign keys automatically
- Enforces row limits, query timeouts, and read-only transactions
- Returns clean, JSON-serializable dictionaries and Pandas DataFrames
- Never exposes passwords in error messages or logs
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from config import Settings, configure_logging, get_settings
from utils.sql_validator import validate_read_only_sql

logger: logging.Logger = configure_logging()


def _serialize_value(value: Any) -> Any:
    """Convert database values (Decimal, date, datetime, bytes) into JSON-safe types."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


def _sanitize_db_error(exc: Exception, settings: Settings | None = None) -> str:
    """Return a clean, user-friendly error message with any secret stripped out."""
    message = str(exc)
    if settings and settings.db_password:
        message = message.replace(settings.db_password, "***")
    return message


class DatabaseManager:
    """Manages read-only SQLAlchemy connections, schema inspection, and query execution."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: Engine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_engine = engine is None
        self.engine: Engine = engine if engine is not None else self._create_mysql_engine()

    def _create_mysql_engine(self) -> Engine:
        """Build a pooled SQLAlchemy engine for MySQL using PyMySQL."""
        url = URL.create(
            drivername="mysql+pymysql",
            username=self.settings.db_user,
            password=self.settings.db_password,
            host=self.settings.db_host,
            port=self.settings.db_port,
            database=self.settings.db_name,
            query={"charset": "utf8mb4"},
        )
        return create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_size=5,
            max_overflow=5,
            connect_args={
                "connect_timeout": min(self.settings.query_timeout_seconds, 10),
                "read_timeout": self.settings.query_timeout_seconds,
                "write_timeout": self.settings.query_timeout_seconds,
            },
        )

    @property
    def dialect_name(self) -> str:
        """Return the SQLAlchemy dialect name (e.g., 'mysql' or 'sqlite')."""
        return self.engine.dialect.name

    def close(self) -> None:
        """Dispose the underlying SQLAlchemy connection pool."""
        if self._owns_engine:
            self.engine.dispose()

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 1. Connectivity Check
    # ------------------------------------------------------------------

    def test_connection(self) -> dict[str, Any]:
        """Test database connectivity and return structured status metadata."""
        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                if self.dialect_name == "mysql":
                    version = conn.execute(text("SELECT VERSION()")).scalar()
                    active_db = conn.execute(text("SELECT DATABASE()")).scalar()
                else:
                    version = f"{self.dialect_name}"
                    active_db = self.settings.db_name

            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "connected": True,
                "dialect": self.dialect_name,
                "database": active_db,
                "server_version": str(version),
                "host": self.settings.db_host,
                "port": self.settings.db_port,
                "user": self.settings.db_user,
                "latency_ms": elapsed_ms,
                "message": f"Successfully connected to `{active_db}` ({version}).",
            }
        except OperationalError as exc:
            clean_err = _sanitize_db_error(exc, self.settings)
            logger.error("Database connection failed: %s", clean_err)
            return {
                "connected": False,
                "dialect": self.dialect_name,
                "database": self.settings.db_name,
                "host": self.settings.db_host,
                "port": self.settings.db_port,
                "user": self.settings.db_user,
                "error": clean_err,
                "message": (
                    "Could not connect to MySQL. Check that MySQL Server is running "
                    "and your DB_HOST, DB_PORT, DB_NAME, DB_USER, and DB_PASSWORD in `.env` are correct."
                ),
            }
        except SQLAlchemyError as exc:
            clean_err = _sanitize_db_error(exc, self.settings)
            logger.error("Unexpected database error during connection test: %s", clean_err)
            return {
                "connected": False,
                "error": clean_err,
                "message": "Database connection test failed due to an unexpected SQLAlchemy error.",
            }

    # ------------------------------------------------------------------
    # 2. Automatic Schema & Table Inspection
    # ------------------------------------------------------------------

    def list_tables(self) -> list[str]:
        """Return sorted list of table names in the database."""
        inspector = inspect(self.engine)
        return sorted(inspector.get_table_names())

    def get_database_schema(self) -> dict[str, Any]:
        """
        Inspect all tables, columns, data types, primary keys, foreign keys,
        and row counts so Claude can accurately write JOINs and aggregations.
        """
        try:
            inspector = inspect(self.engine)
            table_names = sorted(inspector.get_table_names())
            tables_info: list[dict[str, Any]] = []
            relationships: list[dict[str, str]] = []

            with self.engine.connect() as conn:
                for table in table_names:
                    columns_meta = inspector.get_columns(table)
                    pk_constraint = inspector.get_pk_constraint(table) or {}
                    pk_cols = set(pk_constraint.get("constrained_columns") or [])
                    fks = inspector.get_foreign_keys(table) or []

                    fk_lookup: dict[str, str] = {}
                    for fk in fks:
                        ref_table = fk.get("referred_table", "")
                        ref_cols = fk.get("referred_columns") or []
                        for local_col, ref_col in zip(fk.get("constrained_columns") or [], ref_cols):
                            target = f"{ref_table}.{ref_col}"
                            fk_lookup[local_col] = target
                            relationships.append(
                                {
                                    "from_table": table,
                                    "from_column": local_col,
                                    "to_table": ref_table,
                                    "to_column": ref_col,
                                }
                            )

                    row_count = self._safe_table_row_count(conn, table)

                    formatted_columns = [
                        {
                            "name": col["name"],
                            "type": str(col["type"]),
                            "nullable": bool(col.get("nullable", True)),
                            "primary_key": col["name"] in pk_cols,
                            "foreign_key": fk_lookup.get(col["name"]),
                        }
                        for col in columns_meta
                    ]

                    tables_info.append(
                        {
                            "table_name": table,
                            "row_count": row_count,
                            "columns": formatted_columns,
                        }
                    )

            return {
                "success": True,
                "database": self.settings.db_name,
                "table_count": len(tables_info),
                "tables": tables_info,
                "relationships": relationships,
            }
        except SQLAlchemyError as exc:
            clean_err = _sanitize_db_error(exc, self.settings)
            logger.error("Failed to inspect database schema: %s", clean_err)
            return {"success": False, "error": clean_err}

    def get_table_details(self, table_name: str, sample_limit: int = 5) -> dict[str, Any]:
        """
        Return full column metadata, keys, indexes, row count, and sample rows
        for a single verified table.
        """
        clean_name = (table_name or "").strip()
        if not clean_name:
            return {"success": False, "error": "Table name must not be empty."}

        try:
            inspector = inspect(self.engine)
            valid_tables = inspector.get_table_names()
            # Case-insensitive lookup mapped back to the real table identifier
            table_map = {t.lower(): t for t in valid_tables}
            if clean_name.lower() not in table_map:
                return {
                    "success": False,
                    "error": (
                        f"Table '{clean_name}' does not exist. "
                        f"Available tables: {', '.join(sorted(valid_tables))}"
                    ),
                }

            real_table = table_map[clean_name.lower()]
            columns_meta = inspector.get_columns(real_table)
            pk_cols = set((inspector.get_pk_constraint(real_table) or {}).get("constrained_columns") or [])
            fks = inspector.get_foreign_keys(real_table) or []
            indexes = inspector.get_indexes(real_table) or []

            safe_limit = max(1, min(sample_limit, 20))
            quoted_table = self.engine.dialect.identifier_preparer.quote(real_table)

            with self.engine.connect() as conn:
                row_count = self._safe_table_row_count(conn, real_table)
                result = conn.execute(text(f"SELECT * FROM {quoted_table} LIMIT :lim"), {"lim": safe_limit})
                col_names = list(result.keys())
                sample_rows = [
                    {col: _serialize_value(val) for col, val in zip(col_names, row)}
                    for row in result.fetchall()
                ]

            return {
                "success": True,
                "table_name": real_table,
                "row_count": row_count,
                "columns": [
                    {
                        "name": col["name"],
                        "type": str(col["type"]),
                        "nullable": bool(col.get("nullable", True)),
                        "primary_key": col["name"] in pk_cols,
                    }
                    for col in columns_meta
                ],
                "foreign_keys": [
                    {
                        "columns": fk.get("constrained_columns") or [],
                        "referred_table": fk.get("referred_table"),
                        "referred_columns": fk.get("referred_columns") or [],
                    }
                    for fk in fks
                ],
                "indexes": [
                    {
                        "name": idx.get("name"),
                        "columns": idx.get("column_names") or [],
                        "unique": bool(idx.get("unique", False)),
                    }
                    for idx in indexes
                ],
                "sample_rows": sample_rows,
            }
        except SQLAlchemyError as exc:
            clean_err = _sanitize_db_error(exc, self.settings)
            logger.error("Failed to inspect table '%s': %s", clean_name, clean_err)
            return {"success": False, "error": clean_err}

    def _safe_table_row_count(self, conn: Any, table_name: str) -> int:
        """Count rows for an already-verified table name."""
        quoted = self.engine.dialect.identifier_preparer.quote(table_name)
        count = conn.execute(text(f"SELECT COUNT(*) FROM {quoted}")).scalar()
        return int(count or 0)

    # ------------------------------------------------------------------
    # 3. Read-Only Query Execution
    # ------------------------------------------------------------------

    def execute_read_only_query(
        self,
        query: str,
        max_rows: int | None = None,
        timeout_seconds: int | None = None,
        validate: bool = True,
    ) -> dict[str, Any]:
        """
        Execute a single read-only SQL query and return structured results.

        Enforces:
        - AST-based SQL validation via `sqlglot` (defense-in-depth)
        - Row cap (`max_rows`, default from settings)
        - Query timeout on MySQL (`SET SESSION MAX_EXECUTION_TIME`)
        - Read-only transaction mode on MySQL
        - Clean JSON serialization for Decimal/date values
        """
        sql = (query or "").strip()
        if not sql:
            return {"success": False, "error": "SQL query must not be empty."}

        row_limit = max_rows if max_rows is not None else self.settings.max_query_rows
        row_limit = max(1, min(row_limit, 1000))
        timeout_sec = timeout_seconds if timeout_seconds is not None else self.settings.query_timeout_seconds

        if validate:
            target_dialect = "sqlite" if self.dialect_name == "sqlite" else "mysql"
            # Allow 1 extra row in the SQL LIMIT so fetchmany(row_limit + 1) can accurately
            # detect whether more rows exist beyond `row_limit` while still returning at most `row_limit`.
            validation = validate_read_only_sql(sql, max_rows=row_limit + 1, dialect=target_dialect)
            if not validation.is_valid:
                logger.warning("DatabaseManager blocked unsafe SQL: %s", validation.error)
                return {
                    "success": False,
                    "blocked": True,
                    "query": sql,
                    "error": validation.error,
                }
            sql = validation.normalized_sql

        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                if self.dialect_name == "mysql":
                    # Enforce MySQL server-side statement timeout (milliseconds) and read-only txn
                    try:
                        conn.execute(text(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_sec * 1000)}"))
                    except SQLAlchemyError:
                        logger.debug("MAX_EXECUTION_TIME not supported by this MySQL server version.")
                    conn.execute(text("SET TRANSACTION READ ONLY"))

                result = conn.execute(text(sql))

                if not result.returns_rows:
                    return {
                        "success": False,
                        "error": "Query did not return any result set. Only read-only SELECT queries are allowed.",
                    }

                columns = list(result.keys())
                # Fetch one extra row to know whether results were truncated by the row limit
                fetched = result.fetchmany(row_limit + 1)
                truncated = len(fetched) > row_limit
                if truncated:
                    fetched = fetched[:row_limit]

                rows = [
                    {col: _serialize_value(val) for col, val in zip(columns, row)}
                    for row in fetched
                ]

            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "success": True,
                "query": sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
                "max_rows": row_limit,
                "execution_time_ms": elapsed_ms,
            }
        except SQLAlchemyError as exc:
            clean_err = _sanitize_db_error(exc, self.settings)
            logger.warning("SQL execution failed: %s", clean_err)
            return {
                "success": False,
                "query": sql,
                "error": clean_err,
            }

    def query_to_dataframe(
        self,
        query: str,
        max_rows: int | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Execute a read-only query and return `(DataFrame, metadata_dict)`."""
        result = self.execute_read_only_query(query, max_rows=max_rows)
        if not result.get("success"):
            return pd.DataFrame(), result
        df = pd.DataFrame(result["rows"], columns=result["columns"])
        return df, result


if __name__ == "__main__":
    # Quick standalone CLI check: python database.py
    import json

    settings = get_settings()
    print("Loaded configuration (secrets masked):")
    print(json.dumps(settings.safe_summary(), indent=2))

    with DatabaseManager(settings=settings) as db:
        status = db.test_connection()
        print("\nConnection test:")
        print(json.dumps(status, indent=2))

        if status.get("connected"):
            schema = db.get_database_schema()
            print("\nDatabase schema summary:")
            print(json.dumps(schema, indent=2))
