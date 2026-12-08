-- ============================================================================
-- Claude-Connected SQL Insight Agent (MCP) - Database Schema
-- ============================================================================
-- Database: sql_insight_db
-- Engine:   MySQL 8.0+ (InnoDB, utf8mb4)
--
-- Tables:
--   1. customers - Registered business customers and their cities
--   2. products  - Product catalog with categories and unit prices
--   3. orders    - Transactional order records linked to customers & products
-- ============================================================================

CREATE DATABASE IF NOT EXISTS sql_insight_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE sql_insight_db;

-- 1. Customers table
CREATE TABLE IF NOT EXISTS customers (
    customer_id       INT AUTO_INCREMENT PRIMARY KEY,
    customer_name     VARCHAR(120) NOT NULL,
    city              VARCHAR(100) NOT NULL,
    registration_date DATE NOT NULL,
    INDEX idx_customers_city (city),
    INDEX idx_customers_registration_date (registration_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 2. Products table
CREATE TABLE IF NOT EXISTS products (
    product_id   INT AUTO_INCREMENT PRIMARY KEY,
    product_name VARCHAR(150) NOT NULL,
    category     VARCHAR(80) NOT NULL,
    price        DECIMAL(10, 2) NOT NULL,
    CONSTRAINT chk_products_price_positive CHECK (price > 0),
    INDEX idx_products_category (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Orders table
CREATE TABLE IF NOT EXISTS orders (
    order_id    INT AUTO_INCREMENT PRIMARY KEY,
    customer_id INT NOT NULL,
    product_id  INT NOT NULL,
    quantity    INT NOT NULL,
    order_date  DATE NOT NULL,
    CONSTRAINT chk_orders_quantity_positive CHECK (quantity > 0),
    CONSTRAINT fk_orders_customer
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    CONSTRAINT fk_orders_product
        FOREIGN KEY (product_id) REFERENCES products(product_id)
        ON UPDATE CASCADE
        ON DELETE RESTRICT,
    INDEX idx_orders_order_date (order_date),
    INDEX idx_orders_customer_id (customer_id),
    INDEX idx_orders_product_id (product_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ============================================================================
-- Dedicated Read-Only User Setup (Run as MySQL Admin / root)
-- ============================================================================
-- Replace 'REPLACE_WITH_STRONG_PASSWORD' with the same password stored in .env
-- under DB_PASSWORD. You can also run:
--     python database/seed_data.py --setup-readonly-user
--
-- CREATE USER IF NOT EXISTS 'sql_insight_ro'@'localhost'
--     IDENTIFIED BY 'REPLACE_WITH_STRONG_PASSWORD';
-- CREATE USER IF NOT EXISTS 'sql_insight_ro'@'127.0.0.1'
--     IDENTIFIED BY 'REPLACE_WITH_STRONG_PASSWORD';
--
-- REVOKE ALL PRIVILEGES, GRANT OPTION FROM 'sql_insight_ro'@'localhost';
-- REVOKE ALL PRIVILEGES, GRANT OPTION FROM 'sql_insight_ro'@'127.0.0.1';
--
-- GRANT SELECT ON sql_insight_db.* TO 'sql_insight_ro'@'localhost';
-- GRANT SELECT ON sql_insight_db.* TO 'sql_insight_ro'@'127.0.0.1';
-- FLUSH PRIVILEGES;
-- ============================================================================
