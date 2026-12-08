"""
Automated tests for `config.py` and `database.py`.

Uses an in-memory SQLite mirror of the exact `customers`, `products`, and `orders`
schema populated by `database/seed_data.py` so tests run fast and reliably anywhere,
even before a local MySQL server is started.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from config import Settings, get_settings
from database import DatabaseManager


def _load_seed_generator():
    """Load `generate_sample_data` from `database/seed_data.py` without shadowing `database.py`."""
    seed_path = Path(__file__).resolve().parent.parent / "database" / "seed_data.py"
    spec = importlib.util.spec_from_file_location("seed_data_module", seed_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_sample_data


generate_sample_data = _load_seed_generator()


@pytest.fixture()
def sample_db_manager() -> DatabaseManager:
    """Create an in-memory SQLite DatabaseManager seeded with realistic project data."""
    engine = create_engine("sqlite:///:memory:", future=True)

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

        customers, products, orders = generate_sample_data(num_customers=40, num_orders=250)
        # Convert Decimal/date for SQLite binding cleanly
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

    test_settings = Settings(
        gemini_api_key="AIzaSy-test-secret-api-key",
        gemini_model="gemini-2.5-flash",
        db_host="127.0.0.1",
        db_port=3306,
        db_name="sql_insight_db",
        db_user="sql_insight_ro",
        db_password="super_secret_db_password",
        max_query_rows=50,
        query_timeout_seconds=10,
    )
    manager = DatabaseManager(settings=test_settings, engine=engine)
    yield manager
    engine.dispose()


def test_settings_mask_secrets() -> None:
    """Ensure secrets never appear in `repr()` or `safe_summary()`."""
    settings = Settings(
        gemini_api_key="AIzaSy-secret-12345",
        gemini_model="gemini-2.5-flash",
        db_host="127.0.0.1",
        db_port=3306,
        db_name="sql_insight_db",
        db_user="sql_insight_ro",
        db_password="ultra_secret_password",
        max_query_rows=200,
        query_timeout_seconds=15,
    )
    assert "AIzaSy-secret-12345" not in repr(settings)
    assert "ultra_secret_password" not in repr(settings)

    summary = settings.safe_summary()
    assert summary["gemini_api_key"] == "configured"
    assert summary["db_password"] == "***"
    assert "ultra_secret_password" not in str(summary)


def test_connection_check(sample_db_manager: DatabaseManager) -> None:
    """Verify `test_connection()` returns a structured success response."""
    status = sample_db_manager.test_connection()
    assert status["connected"] is True
    assert status["database"] == "sql_insight_db"
    assert "latency_ms" in status


def test_get_database_schema_discovers_tables_and_fks(sample_db_manager: DatabaseManager) -> None:
    """Verify automatic schema inspection detects all 3 tables, row counts, and foreign keys."""
    schema = sample_db_manager.get_database_schema()
    assert schema["success"] is True
    assert schema["table_count"] == 3

    table_map = {t["table_name"]: t for t in schema["tables"]}
    assert set(table_map.keys()) == {"customers", "products", "orders"}
    assert table_map["customers"]["row_count"] == 40
    assert table_map["products"]["row_count"] == 36
    assert table_map["orders"]["row_count"] == 250

    fk_pairs = {(r["from_table"], r["from_column"], r["to_table"]) for r in schema["relationships"]}
    assert ("orders", "customer_id", "customers") in fk_pairs
    assert ("orders", "product_id", "products") in fk_pairs


def test_get_table_details_valid_and_invalid(sample_db_manager: DatabaseManager) -> None:
    """Verify `get_table_details()` returns sample rows and rejects nonexistent tables."""
    details = sample_db_manager.get_table_details("products", sample_limit=3)
    assert details["success"] is True
    assert details["table_name"] == "products"
    assert len(details["sample_rows"]) == 3

    missing = sample_db_manager.get_table_details("nonexistent_table; DROP TABLE orders;")
    assert missing["success"] is False
    assert "does not exist" in missing["error"]


def test_execute_join_query_and_dataframe(sample_db_manager: DatabaseManager) -> None:
    """Verify JOIN + aggregation queries return accurate rows and DataFrames."""
    sql = """
        SELECT p.category,
               COUNT(o.order_id) AS order_count,
               ROUND(SUM(o.quantity * p.price), 2) AS total_revenue
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        GROUP BY p.category
        ORDER BY total_revenue DESC
    """
    df, meta = sample_db_manager.query_to_dataframe(sql)
    assert meta["success"] is True
    assert not df.empty
    assert list(df.columns) == ["category", "order_count", "total_revenue"]
    assert df["order_count"].sum() == 250
    assert df["total_revenue"].sum() > 0


def test_row_limit_truncation(sample_db_manager: DatabaseManager) -> None:
    """Verify queries returning more rows than `max_rows` are safely truncated."""
    result = sample_db_manager.execute_read_only_query("SELECT * FROM orders", max_rows=10)
    assert result["success"] is True
    assert result["row_count"] == 10
    assert result["truncated"] is True


def test_invalid_sql_returns_clean_error(sample_db_manager: DatabaseManager) -> None:
    """Verify broken SQL syntax returns a structured error instead of crashing."""
    result = sample_db_manager.execute_read_only_query("SELECT * FROM missing_xyz_table")
    assert result["success"] is False
    assert "error" in result


def test_database_manager_blocks_destructive_sql_directly(sample_db_manager: DatabaseManager) -> None:
    """Defense-in-depth: DatabaseManager itself rejects destructive SQL via sqlglot."""
    result = sample_db_manager.execute_read_only_query("DROP TABLE orders")
    assert result["success"] is False
    assert result.get("blocked") is True


def test_get_settings_loads_defaults() -> None:
    """Verify `get_settings()` returns valid default bounds."""
    s = get_settings()
    assert 1 <= s.max_query_rows <= 1000
    assert 1 <= s.query_timeout_seconds <= 120


def test_dashboard_metrics_pipeline(sample_db_manager: DatabaseManager) -> None:
    """Verify the Overview Dashboard SQL aggregation & anomaly pipeline works end-to-end."""
    from app import load_dashboard_data

    data = load_dashboard_data(sample_db_manager)
    assert data["success"] is True

    kpis = data["kpis"]
    assert kpis["total_orders"] == 250
    assert kpis["total_customers"] == 40
    assert kpis["total_revenue"] > 0
    assert kpis["avg_order_value"] > 0

    assert not data["monthly_df"].empty
    assert not data["top_products_df"].empty
    assert len(data["category_df"]) == 6
    assert not data["city_df"].empty
