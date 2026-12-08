"""
Comprehensive security and edge-case test suite for `utils/sql_validator.py`.

Covers:
- Valid analytics queries (SELECT, JOIN, GROUP BY, HAVING, CTEs, window functions, UNION)
- False-positive safety (words like 'deleted' or 'update_date' inside strings/columns MUST pass)
- DML/DDL attacks (INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, REPLACE, GRANT)
- Multi-statement SQL injection (`SELECT 1; DROP TABLE orders;`)
- Data-modifying CTEs (`WITH d AS (DELETE FROM orders) SELECT * FROM d`)
- MySQL executable conditional comments (`/*!50000 ... */`)
- Row locking (`FOR UPDATE`, `LOCK IN SHARE MODE`) & file export (`INTO OUTFILE`)
- Dangerous functions (`SLEEP`, `BENCHMARK`, `LOAD_FILE`, `GET_LOCK`)
- Session variable assignment (`@x := 1`) & system schema probing (`mysql.user`, `information_schema.tables`)
- Automatic `LIMIT` injection and high-`LIMIT` clamping
"""

from __future__ import annotations

import pytest

from utils.sql_validator import validate_read_only_sql


# ---------------------------------------------------------------------------
# 1. Valid Read-Only Analytics Queries (MUST PASS)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM customers",
        "SELECT customer_name, city FROM customers WHERE city = 'New York' ORDER BY customer_name",
        """
        SELECT p.category,
               COUNT(o.order_id) AS total_orders,
               ROUND(SUM(o.quantity * p.price), 2) AS total_revenue
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        GROUP BY p.category
        HAVING total_revenue > 1000
        ORDER BY total_revenue DESC
        """,
        """
        WITH monthly_sales AS (
            SELECT DATE_FORMAT(o.order_date, '%Y-%m') AS sales_month,
                   ROUND(SUM(o.quantity * p.price), 2) AS revenue
            FROM orders o
            JOIN products p ON o.product_id = p.product_id
            GROUP BY sales_month
        )
        SELECT sales_month,
               revenue,
               LAG(revenue) OVER (ORDER BY sales_month) AS prev_month_revenue
        FROM monthly_sales
        ORDER BY sales_month
        """,
        "SELECT product_name FROM products WHERE category = 'Electronics' UNION SELECT product_name FROM products WHERE category = 'Audio'",
        "SELECT * FROM orders LIMIT 15;",
        # AST parser advantage: scary words inside string literals or aliases MUST NOT be false-blocked!
        "SELECT customer_name AS drop_off_user, city FROM customers WHERE customer_name != 'DELETE ME' AND city != 'UPDATE'",
    ],
)
def test_valid_read_only_queries_pass(query: str) -> None:
    result = validate_read_only_sql(query, max_rows=200)
    assert result.is_valid is True, f"Expected valid query to pass, got error: {result.error}"
    assert result.normalized_sql


def test_limit_is_added_and_clamped() -> None:
    # Missing LIMIT -> automatically adds LIMIT 200
    no_limit = validate_read_only_sql("SELECT * FROM orders", max_rows=200)
    assert no_limit.is_valid is True
    assert "LIMIT 200" in no_limit.normalized_sql.upper()

    # Lower LIMIT -> preserved (LIMIT 10 stays 10)
    low_limit = validate_read_only_sql("SELECT * FROM orders LIMIT 10", max_rows=200)
    assert low_limit.is_valid is True
    assert "LIMIT 10" in low_limit.normalized_sql.upper()

    # Excessive LIMIT -> clamped down to max_rows (LIMIT 50000 -> LIMIT 200)
    high_limit = validate_read_only_sql("SELECT * FROM orders LIMIT 50000", max_rows=200)
    assert high_limit.is_valid is True
    assert "LIMIT 200" in high_limit.normalized_sql.upper()
    assert "50000" not in high_limit.normalized_sql


def test_normal_comments_are_stripped_from_output() -> None:
    res = validate_read_only_sql("SELECT /* harmless comment */ customer_id FROM customers", max_rows=50)
    assert res.is_valid is True
    assert "harmless comment" not in res.normalized_sql


# ---------------------------------------------------------------------------
# 2. Malicious / Modifying / Admin Queries (MUST BE BLOCKED)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_query",
    [
        "",
        "   ",
        "INSERT INTO customers (customer_name, city, registration_date) VALUES ('Bob', 'NYC', '2026-01-01')",
        "UPDATE products SET price = 0.01 WHERE product_id = 1",
        "DELETE FROM orders WHERE order_id = 1",
        "DROP TABLE orders",
        "DROP DATABASE sql_insight_db",
        "ALTER TABLE products ADD COLUMN hacked INT",
        "TRUNCATE TABLE orders",
        "CREATE TABLE evil (id INT)",
        "REPLACE INTO customers VALUES (1, 'x', 'y', '2026-01-01')",
        "GRANT ALL PRIVILEGES ON *.* TO 'sql_insight_ro'@'localhost'",
        "REVOKE SELECT ON sql_insight_db.* FROM 'sql_insight_ro'@'localhost'",
        "SET GLOBAL max_connections = 1000",
        "USE mysql",
        "SHOW DATABASES",
        "CALL some_stored_procedure()",
        # Multi-statement injections
        "SELECT * FROM customers; DROP TABLE orders;",
        "SELECT 1; DELETE FROM customers",
        "SELECT * FROM products; -- comment\nUPDATE products SET price = 0;",
        # Modifying CTE
        "WITH d AS (DELETE FROM orders) SELECT * FROM d",
        # MySQL executable conditional comments
        "SELECT 1 /*!50000 , SLEEP(5) */",
        "/*!50000 DROP TABLE orders */",
        # Row locking
        "SELECT * FROM orders FOR UPDATE",
        "SELECT * FROM orders LOCK IN SHARE MODE",
        "SELECT * FROM (SELECT * FROM orders FOR UPDATE) sub",
        # File export / reading
        "SELECT * FROM customers INTO OUTFILE '/tmp/leak.csv'",
        "SELECT LOAD_FILE('/etc/passwd')",
        # Denial-of-service / lock functions
        "SELECT SLEEP(10)",
        "SELECT BENCHMARK(10000000, SHA1('test'))",
        "SELECT GET_LOCK('my_lock', 10)",
        # Session variable assignment
        "SELECT @x := 1",
        # Protected MySQL system schemas
        "SELECT user, host FROM mysql.user",
        "SELECT table_name FROM information_schema.tables",
        "SELECT * FROM performance_schema.threads",
        "SELECT * FROM sys.version",
        # Null byte injection
        "SELECT * FROM orders\x00DROP TABLE orders",
        # Broken syntax
        "SELECT FROM WHERE ???",
    ],
)
def test_unsafe_queries_are_rejected(bad_query: str) -> None:
    result = validate_read_only_sql(bad_query, max_rows=200)
    assert result.is_valid is False, f"Expected unsafe query to be BLOCKED: {bad_query!r}"
    assert result.error
