# Gemini-Connected SQL Insight Agent (MCP)

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-Free%20Tier%20API-4285F4?logo=google&logoColor=white)
![MCP](https://img.shields.io/badge/Protocol-Model%20Context%20Protocol-6366F1)
![MySQL](https://img.shields.io/badge/Database-MySQL%208.0-4479A1?logo=mysql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)

> **Ask business questions in plain English. Let Google Gemini inspect your MySQL schema, generate AST-validated read-only SQL, execute it safely over the Model Context Protocol (MCP), and return verified insights with interactive Plotly visualizations.**

---

## Project Overview

**SQL Insight Agent (Gemini + MCP)** is a production-minded, security-first AI analytics application built with Python, MySQL, the **Model Context Protocol (MCP)**, **Google Gemini Free Tier API (`google-genai`)**, **SQLAlchemy**, **Pandas**, **Plotly**, and **Streamlit**.

Rather than exposing database credentials or raw execution access directly to an LLM, the application separates the AI reasoning client from a dedicated **local Python MCP server (`server.py`)** communicating over `stdio`. Every SQL query passes through an **Abstract Syntax Tree (AST) security validator (`sqlglot`)** before executing against a dedicated **`SELECT`-only MySQL user** with row limits and query timeouts.

---

## System Architecture

```mermaid
flowchart TD
    U["Business User (Browser)"] --> UI["Streamlit SaaS App (app.py)\nDashboard | AI Chat | History | Explorer | About"]
    UI --> AGENT["Gemini AI + MCP Client (agent.py)\nGoogle GenAI SDK (Function Calling)"]
    AGENT <-->|"Gemini API (Free Tier)"| GEMINI["Google Gemini 2.5 Flash\n(Schema Reasoning & SQL Generation)"]
    AGENT <-->|"JSON-RPC over stdio"| MCP["Local Python MCP Server (server.py)\nget_database_schema | get_table_details | run_sql_query"]
    MCP --> VAL["AST SQL Security Validator\n(utils/sql_validator.py via sqlglot)"]
    VAL --> DB["SQLAlchemy + PyMySQL Layer (database.py)\nRow Cap | Timeout | Read-Only Txn"]
    DB --> MYSQL[("MySQL 8.0: sql_insight_db\nDedicated SELECT-only user: sql_insight_ro")]
    DB --> VIZ["Pandas + Plotly Visualizations\n(utils/helpers.py)"]
    VIZ --> UI
```

---

## Technologies Used

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ / 3.12 | Core application, MCP server, and test suite |
| **LLM** | Google Gemini Free Tier (`google-genai`) | Natural-language understanding, function calling, SQL generation & insights |
| **Protocol** | Model Context Protocol (`mcp`) | Standardized `stdio` client/server tool discovery and execution |
| **Database** | MySQL 8.0 (`sql_insight_db`) | Normalized relational business dataset (150 customers, 36 products, 1,500 orders) |
| **ORM / Driver** | SQLAlchemy 2.x + PyMySQL + Cryptography | Pooled connectivity, schema/FK reflection, read-only execution |
| **SQL Security** | `sqlglot` | Dialect-aware SQL AST parser blocking unsafe statements & functions |
| **Analytics & Charts** | Pandas + Plotly | DataFrame transformations and interactive SaaS visualizations |
| **Frontend UI** | Streamlit | Multi-page dashboard & chat interface with stable Dark & Light themes |
| **Config & Tests** | `python-dotenv` + `pytest` | Environment secret management and automated test verification |

---

## Core Features

1. **Natural Language to SQL (via MCP):** Dynamically discovers `get_database_schema`, `get_table_details`, and `run_sql_query`, writes verified `SELECT` / CTE / `JOIN` queries, self-corrects syntax errors, and grounds every number in actual query rows.
2. **Overview Dashboard:** 4 executive KPI cards (Total Revenue, Total Orders, Total Customers, Average Order Value with MoM deltas), 4 interactive Plotly charts (Revenue Trend, Category Share, Top 10 Products, Revenue by City), statistical anomaly detection, and Gemini AI executive insights.
3. **AI SQL Assistant:** Multi-turn chat interface with quick-start business questions, expandable SQL viewer, auto-recommended Plotly charts, downloadable CSV tables, and MCP tool audit trail.
4. **Query History & Database Explorer:** Filterable query audit log, live schema/foreign-key inspector, sample row viewer, and an AST-validated Read-Only SQL Playground.
5. **Instant Sample Mode:** Automatically falls back to the built-in 1,500-order sample dataset if local MySQL isn't running yet, so the dashboard opens smoothly with zero startup lag.

---

## Installation & Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Your Free Gemini API Key
1. Get a free API key at **[aistudio.google.com/apikey](https://aistudio.google.com/apikey)**.
2. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Paste your key into `.env`:
   ```env
   GEMINI_API_KEY=AIzaSy_your_free_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

### 3. Optional: Set Up Local MySQL (`sql_insight_db`)
```powershell
# Preview sample data stats without MySQL
.\.venv\Scripts\python.exe database/seed_data.py --dry-run

# Create tables, insert 150 customers / 36 products / 1,500 orders, and configure read-only user
.\.venv\Scripts\python.exe database/seed_data.py --reset --setup-readonly-user

# Verify Python-MySQL read-only connectivity
.\.venv\Scripts\python.exe database.py
```

### 4. Run the Application & Tests
```powershell
# Launch the Streamlit dashboard (opens http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Ask a question from the CLI
.\.venv\Scripts\python.exe agent.py "What are the top 5 products by total revenue?" --in-memory-sample

# Run the complete automated test suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Security Defense-in-Depth

1. **Least-Privilege MCP Tools:** Exposes only 3 read-only database tools—no filesystem, shell, or admin access.
2. **AST SQL Parsing (`sqlglot`):** Rejects DML/DDL (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `GRANT`), multi-statement injection, modifying CTEs, MySQL executable comments (`/*! ... */`), row locks (`FOR UPDATE`), file exports (`INTO OUTFILE`), dangerous functions (`SLEEP`, `BENCHMARK`, `LOAD_FILE`), session variable writes (`@x := 1`), and protected system schemas.
3. **Execution Guardrails:** Automatic `LIMIT` clamping (`MAX_QUERY_ROWS`), MySQL `MAX_EXECUTION_TIME` timeouts, and `SET TRANSACTION READ ONLY`.
4. **Secret Isolation:** Dedicated `SELECT`-only MySQL account (`sql_insight_ro`), `.env` git-ignored, all keys/passwords masked in logs and UI errors.
