"""
Seed script for the `sql_insight_db` MySQL database.

Generates realistic, reproducible e-commerce / SaaS hardware analytics data:
- 150 customers across 12 major US cities
- 36 products across 6 product categories
- 1,500 orders across 23 months (2025-01-01 to 2026-11-30) with realistic
  seasonality, repeat buyers, city weights, and clear sales patterns

Usage:
    # Preview generated dataset stats without connecting to MySQL
    python database/seed_data.py --dry-run

    # Create schema, populate tables, and configure the read-only MySQL user
    python database/seed_data.py --reset --setup-readonly-user
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import SQLAlchemyError

# Load environment variables from project root .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Realistic Reference Data
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Aarav", "Sophia", "Liam", "Olivia", "Noah", "Emma", "Ethan", "Ava",
    "Lucas", "Mia", "Mason", "Amelia", "Logan", "Harper", "Elijah", "Evelyn",
    "James", "Abigail", "Benjamin", "Emily", "Daniel", "Chloe", "Henry", "Ella",
    "Jackson", "Aria", "Sebastian", "Scarlett", "Mateo", "Grace", "Rohan", "Priya",
    "Ananya", "Vikram", "Neha", "Kabir", "Maya", "Zara", "Caleb", "Hannah",
    "Owen", "Nora", "Leo", "Lily", "Nathan", "Zoe", "Ryan", "Stella", "David", "Layla",
]

LAST_NAMES = [
    "Patel", "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Sharma",
    "Verma", "Deshmukh", "Kapoor", "Nair", "Chen", "Kim", "Nguyen", "Singh", "Walker",
]

# Weighted cities so revenue by city shows clear top/mid/emerging markets
CITIES_WEIGHTED = [
    ("New York", 18),
    ("San Francisco", 15),
    ("Chicago", 12),
    ("Seattle", 11),
    ("Austin", 10),
    ("Los Angeles", 10),
    ("Boston", 8),
    ("Denver", 6),
    ("Miami", 5),
    ("Atlanta", 5),
    ("Dallas", 5),
    ("Portland", 4),
]

# (product_name, category, price, popularity_weight)
PRODUCTS_CATALOG: list[tuple[str, str, str, int]] = [
    # Electronics
    ("ProBook 15 Ultra Laptop", "Electronics", "1299.00", 7),
    ("AirSlim 13 Notebook", "Electronics", "999.00", 9),
    ("UltraWide 34\" 4K Monitor", "Electronics", "649.99", 10),
    ("CrispView 27\" QHD Monitor", "Electronics", "379.99", 12),
    ("PixelTab Pro 12 Tablet", "Electronics", "549.00", 8),
    ("MiniDesk Cube PC", "Electronics", "789.00", 5),
    # Audio
    ("QuietWave ANC Headphones", "Audio", "299.99", 14),
    ("StudioPods Pro Earbuds", "Audio", "179.99", 18),
    ("ClearCast USB-C Microphone", "Audio", "129.99", 11),
    ("PulseBar Compact Soundbar", "Audio", "219.00", 7),
    ("EchoMini Smart Speaker", "Audio", "69.99", 15),
    ("HiFi DAC Desktop Amp", "Audio", "159.00", 4),
    # Home & Office
    ("ErgoRise Standing Desk", "Home & Office", "549.00", 9),
    ("CloudMesh Ergonomic Chair", "Home & Office", "429.00", 10),
    ("LumaBar Monitor Light", "Home & Office", "59.99", 16),
    ("DualArm Gas Monitor Mount", "Home & Office", "89.99", 12),
    ("DeskMat Wool Felt XL", "Home & Office", "39.99", 20),
    ("FocusTimer Pomodoro Clock", "Home & Office", "34.99", 14),
    # Accessories
    ("KeyCraft Mechanical Keyboard", "Accessories", "149.99", 15),
    ("GlidePro Wireless Mouse", "Accessories", "79.99", 22),
    ("ThunderDock 12-in-1 Hub", "Accessories", "189.00", 13),
    ("VoltMax 140W GaN Charger", "Accessories", "84.99", 19),
    ("ArmorSleeve 15\" Laptop Case", "Accessories", "44.99", 17),
    ("SwiftSSD 2TB NVMe External", "Accessories", "169.99", 14),
    # Fitness Tech
    ("PulseTrack Smart Watch X", "Fitness Tech", "329.00", 12),
    ("VitalRing Sleep Tracker", "Fitness Tech", "249.00", 9),
    ("SmartScale Body Analyzer", "Fitness Tech", "74.99", 13),
    ("HydroSync Smart Bottle", "Fitness Tech", "54.99", 11),
    ("StridePod Running Sensor", "Fitness Tech", "94.99", 6),
    ("RecoverGun Mini Massager", "Fitness Tech", "139.00", 10),
    # Software & Cloud
    ("CloudVault 2TB Annual Plan", "Software & Cloud", "99.00", 18),
    ("SecureVPN Team Annual", "Software & Cloud", "79.00", 15),
    ("FlowNotes Pro Subscription", "Software & Cloud", "59.00", 16),
    ("DataSync Backup Suite", "Software & Cloud", "119.00", 10),
    ("DesignKit Vector License", "Software & Cloud", "149.00", 8),
    ("CodeAssist IDE Pro Seat", "Software & Cloud", "199.00", 11),
]


# ---------------------------------------------------------------------------
# Data Generation Logic (Pure Python, Deterministic)
# ---------------------------------------------------------------------------

def generate_sample_data(
    num_customers: int = 150,
    num_orders: int = 1500,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate realistic customers, products, and orders datasets."""
    rng = random.Random(seed)

    cities = [c[0] for c in CITIES_WEIGHTED]
    city_weights = [c[1] for c in CITIES_WEIGHTED]

    # 1. Generate Customers (registered between 2024-06-01 and 2026-08-31)
    customers: list[dict[str, Any]] = []
    used_names: set[str] = set()
    reg_start = date(2024, 6, 1)
    reg_span_days = (date(2026, 8, 31) - reg_start).days

    for idx in range(1, num_customers + 1):
        while True:
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break

        # 65% early adopters (registered before 2025-06-01) so early months have rich orders
        if rng.random() < 0.65:
            reg_offset = rng.randint(0, 360)
        else:
            reg_offset = rng.randint(361, reg_span_days)

        customers.append(
            {
                "customer_id": idx,
                "customer_name": name,
                "city": rng.choices(cities, weights=city_weights, k=1)[0],
                "registration_date": reg_start + timedelta(days=reg_offset),
            }
        )

    # 2. Generate Products
    products: list[dict[str, Any]] = []
    product_weights: list[int] = []
    for idx, (prod_name, category, price_str, weight) in enumerate(PRODUCTS_CATALOG, start=1):
        products.append(
            {
                "product_id": idx,
                "product_name": prod_name,
                "category": category,
                "price": Decimal(price_str),
            }
        )
        product_weights.append(weight)

    # 3. Generate Orders across 23 months: 2025-01 through 2026-11
    #    Monthly volume weights simulate growth + seasonal spikes + anomalies
    months: list[tuple[int, int, float]] = [
        # (year, month, relative_order_weight)
        (2025, 1, 0.72),
        (2025, 2, 0.62),  # Post-holiday slowdown
        (2025, 3, 0.80),
        (2025, 4, 0.85),
        (2025, 5, 0.90),
        (2025, 6, 0.95),
        (2025, 7, 1.18),  # Mid-year summer promo spike
        (2025, 8, 0.92),
        (2025, 9, 1.00),
        (2025, 10, 1.08),
        (2025, 11, 1.55),  # Black Friday / holiday peak
        (2025, 12, 1.38),
        (2026, 1, 0.95),
        (2026, 2, 0.82),  # Seasonal dip
        (2026, 3, 1.05),
        (2026, 4, 1.12),
        (2026, 5, 1.18),
        (2026, 6, 1.24),
        (2026, 7, 1.48),  # Summer promo peak
        (2026, 8, 1.15),
        (2026, 9, 1.28),
        (2026, 10, 1.65),  # Unusual Q4 B2B bulk-order surge
        (2026, 11, 1.85),  # Record Black Friday month
    ]

    month_choices = [(y, m) for y, m, _ in months]
    month_weights = [w for _, _, w in months]

    # Power-law customer buying frequency (VIP repeat customers + casual buyers)
    customer_weights = [rng.choices([1, 2, 4, 8], weights=[45, 30, 18, 7], k=1)[0] for _ in customers]

    orders: list[dict[str, Any]] = []
    for order_idx in range(1, num_orders + 1):
        year, month = rng.choices(month_choices, weights=month_weights, k=1)[0]
        # Safe day of month (1..28 works for every month cleanly; allow up to 30 for non-Feb)
        max_day = 28 if month == 2 else 30
        order_dt = date(year, month, rng.randint(1, max_day))

        # Pick an eligible customer who registered on or before order_dt
        eligible_indices = [
            i for i, c in enumerate(customers) if c["registration_date"] <= order_dt
        ]
        if not eligible_indices:
            eligible_indices = [0]
            order_dt = customers[0]["registration_date"]

        eligible_weights = [customer_weights[i] for i in eligible_indices]
        chosen_cust_idx = rng.choices(eligible_indices, weights=eligible_weights, k=1)[0]
        customer = customers[chosen_cust_idx]

        product = rng.choices(products, weights=product_weights, k=1)[0]

        # Realistic quantities: mostly 1-3, occasional team/bulk orders (especially Oct 2026)
        if year == 2026 and month == 10 and rng.random() < 0.14:
            quantity = rng.randint(5, 12)  # Corporate bulk order anomaly
        elif product["price"] >= Decimal("500.00"):
            quantity = rng.choices([1, 2, 3], weights=[78, 17, 5], k=1)[0]
        else:
            quantity = rng.choices([1, 2, 3, 4, 5], weights=[50, 25, 13, 7, 5], k=1)[0]

        orders.append(
            {
                "order_id": order_idx,
                "customer_id": customer["customer_id"],
                "product_id": product["product_id"],
                "quantity": quantity,
                "order_date": order_dt,
            }
        )

    # Sort orders chronologically so order_id roughly follows order_date
    orders.sort(key=lambda r: (r["order_date"], r["customer_id"]))
    for new_id, row in enumerate(orders, start=1):
        row["order_id"] = new_id

    return customers, products, orders


def print_dataset_summary(
    customers: list[dict[str, Any]],
    products: list[dict[str, Any]],
    orders: list[dict[str, Any]],
) -> None:
    """Print quick sanity-check statistics for the generated dataset."""
    price_map = {p["product_id"]: p["price"] for p in products}
    total_revenue = sum(price_map[o["product_id"]] * o["quantity"] for o in orders)
    avg_order_value = total_revenue / len(orders) if orders else Decimal("0.00")
    min_date = min(o["order_date"] for o in orders)
    max_date = max(o["order_date"] for o in orders)
    cities_count = len({c["city"] for c in customers})
    categories_count = len({p["category"] for p in products})

    print("\n--- Sample Dataset Summary ---")
    print(f"Customers     : {len(customers):,} across {cities_count} cities")
    print(f"Products      : {len(products):,} across {categories_count} categories")
    print(f"Orders        : {len(orders):,} ({min_date} to {max_date})")
    print(f"Total Revenue : ${total_revenue:,.2f}")
    print(f"Avg Order Val : ${avg_order_value:,.2f}")
    print("------------------------------\n")


# ---------------------------------------------------------------------------
# MySQL Setup & Seeding Helpers
# ---------------------------------------------------------------------------

def _build_admin_engine(database: str | None = None) -> Engine:
    """Create a SQLAlchemy engine using admin credentials from .env."""
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = int(os.getenv("DB_PORT", "3306"))
    admin_user = os.getenv("DB_ADMIN_USER", "root")
    admin_password = os.getenv("DB_ADMIN_PASSWORD", "")

    if not admin_password:
        print(
            "Warning: DB_ADMIN_PASSWORD is empty in .env. "
            "Attempting connection with blank password..."
        )

    url = URL.create(
        drivername="mysql+pymysql",
        username=admin_user,
        password=admin_password,
        host=host,
        port=port,
        database=database,
        query={"charset": "utf8mb4"},
    )
    return create_engine(url, pool_pre_ping=True)


def apply_schema(engine: Engine) -> None:
    """Execute DDL statements from database/schema.sql."""
    sql_script = SCHEMA_FILE.read_text(encoding="utf-8")
    # Strip single-line SQL comments before splitting on semicolons
    cleaned_lines = [
        line for line in sql_script.splitlines() if not line.strip().startswith("--")
    ]
    cleaned_sql = "\n".join(cleaned_lines)
    statements = [stmt.strip() for stmt in cleaned_sql.split(";") if stmt.strip()]

    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
    print(f"Applied schema from {SCHEMA_FILE.name} successfully.")


def setup_readonly_user(engine: Engine, db_name: str) -> None:
    """Create or update the dedicated read-only MySQL account using .env settings."""
    ro_user = os.getenv("DB_USER", "sql_insight_ro").strip()
    ro_password = os.getenv("DB_PASSWORD", "").strip()

    if not ro_user or not ro_password or ro_password == "replace_with_strong_readonly_password":
        raise ValueError(
            "Please set a real DB_USER and DB_PASSWORD in .env before running --setup-readonly-user."
        )
    if not ro_user.replace("_", "").isalnum():
        raise ValueError("DB_USER must contain only letters, numbers, and underscores.")

    with engine.begin() as conn:
        for host in ("localhost", "127.0.0.1"):
            conn.execute(
                text(f"CREATE USER IF NOT EXISTS '{ro_user}'@'{host}' IDENTIFIED BY :pwd"),
                {"pwd": ro_password},
            )
            conn.execute(
                text(f"ALTER USER '{ro_user}'@'{host}' IDENTIFIED BY :pwd"),
                {"pwd": ro_password},
            )
            conn.execute(
                text(f"REVOKE ALL PRIVILEGES, GRANT OPTION FROM '{ro_user}'@'{host}'")
            )
            conn.execute(
                text(f"GRANT SELECT ON `{db_name}`.* TO '{ro_user}'@'{host}'")
            )
        conn.execute(text("FLUSH PRIVILEGES"))

    print(f"Configured read-only MySQL user '{ro_user}' with SELECT-only access on `{db_name}`.")


def seed_database(reset: bool = False, setup_ro: bool = False) -> None:
    """Create schema, seed data into MySQL, and verify row counts."""
    db_name = os.getenv("DB_NAME", "sql_insight_db").strip()

    # Step 1: Connect without specifying a DB so CREATE DATABASE can run
    server_engine = _build_admin_engine(database=None)
    apply_schema(server_engine)

    if setup_ro:
        setup_readonly_user(server_engine, db_name)
    server_engine.dispose()

    # Step 2: Connect directly to sql_insight_db to populate rows
    db_engine = _build_admin_engine(database=db_name)
    customers, products, orders = generate_sample_data()

    with db_engine.begin() as conn:
        existing_orders = conn.execute(text("SELECT COUNT(*) FROM orders")).scalar() or 0
        if existing_orders > 0 and not reset:
            print(
                f"Database `{db_name}` already contains {existing_orders:,} orders. "
                "Use --reset to clear and re-seed."
            )
            db_engine.dispose()
            return

        if reset:
            conn.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
            conn.execute(text("TRUNCATE TABLE orders"))
            conn.execute(text("TRUNCATE TABLE products"))
            conn.execute(text("TRUNCATE TABLE customers"))
            conn.execute(text("SET FOREIGN_KEY_CHECKS = 1"))
            print("Cleared existing tables (--reset).")

        conn.execute(
            text(
                """
                INSERT INTO customers (customer_id, customer_name, city, registration_date)
                VALUES (:customer_id, :customer_name, :city, :registration_date)
                """
            ),
            customers,
        )
        conn.execute(
            text(
                """
                INSERT INTO products (product_id, product_name, category, price)
                VALUES (:product_id, :product_name, :category, :price)
                """
            ),
            products,
        )
        conn.execute(
            text(
                """
                INSERT INTO orders (order_id, customer_id, product_id, quantity, order_date)
                VALUES (:order_id, :customer_id, :product_id, :quantity, :order_date)
                """
            ),
            orders,
        )

        # Verify actual row counts inside MySQL
        c_cnt = conn.execute(text("SELECT COUNT(*) FROM customers")).scalar()
        p_cnt = conn.execute(text("SELECT COUNT(*) FROM products")).scalar()
        o_cnt = conn.execute(text("SELECT COUNT(*) FROM orders")).scalar()

    db_engine.dispose()
    print(f"Seeded `{db_name}` successfully: {c_cnt:,} customers, {p_cnt:,} products, {o_cnt:,} orders.")
    print_dataset_summary(customers, products, orders)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create and seed the sql_insight_db MySQL database."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate sample data in memory and print summary stats without connecting to MySQL.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Truncate existing tables and re-insert fresh sample records.",
    )
    parser.add_argument(
        "--setup-readonly-user",
        action="store_true",
        help="Create/update the read-only MySQL user defined by DB_USER/DB_PASSWORD in .env.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        customers, products, orders = generate_sample_data()
        print("Dry run succeeded (no database connection made).")
        print_dataset_summary(customers, products, orders)
        return 0

    try:
        seed_database(reset=args.reset, setup_ro=args.setup_readonly_user)
        return 0
    except (SQLAlchemyError, ValueError) as exc:
        print(f"Database setup failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
