# SQL Insight Agent (Gemini + MCP)

A Python analytics web app that lets you ask business questions in plain English against a MySQL database (`sql_insight_db`). Instead of giving an LLM direct access to the database, queries go through a local **Model Context Protocol (MCP)** server that parses and validates every SQL query with `sqlglot` before executing it on a read-only connection.

Built with **Python**, **Google Gemini (`google-genai`)**, **MCP Python SDK**, **MySQL**, **SQLAlchemy**, **sqlglot**, **Pandas**, **Plotly**, **Streamlit**, and **Pytest**.

---

## Screenshots

### Overview Dashboard — KPIs, Monthly Trend & Category Share
![Overview Dashboard KPIs](assets/screenshots/01_overview_dashboard_kpis.jpg)

### Top Products, Revenue by City & SQL Highlights
![Top Products and Revenue by City](assets/screenshots/02_overview_products_and_cities.jpg)

### AI SQL Assistant (Gemini + MCP)
![AI SQL Assistant](assets/screenshots/03_ai_sql_assistant.jpg)

### Database Explorer — Tables, Foreign Keys & Read-Only SQL Playground
![Database Explorer](assets/screenshots/04_database_explorer.jpg)

---

## How It Works

```mermaid
flowchart TD
    U["User (Browser)"] --> UI["Streamlit App (app.py)"]
    UI --> AGENT["Gemini + MCP Client (agent.py)"]
    AGENT <-->|"Function Calling"| GEMINI["Google Gemini 2.5 Flash"]
    AGENT <-->|"JSON-RPC over stdio"| MCP["Local MCP Server (server.py)"]
    MCP --> VAL["AST SQL Validator (sqlglot)"]
    VAL --> DB["SQLAlchemy + PyMySQL (database.py)"]
    DB --> MYSQL[("MySQL 8.0: sql_insight_db\nRead-Only User: sql_insight_ro")]
```

1. **Streamlit (`app.py`)** renders the dashboard, chat interface, query history, and database explorer.
2. **MCP Server (`server.py`)** runs over local `stdio` and exposes only 3 read-only tools:
   - `get_database_schema()` — tables, columns, types, primary/foreign keys, row counts
   - `get_table_details(table_name)` — schema details + sample rows
   - `run_sql_query(query)` — validates and runs a single `SELECT` / CTE query
3. **AST SQL Validator (`utils/sql_validator.py`)** parses SQL with `sqlglot` rather than checking keywords with string matching. It allows `SELECT`, `JOIN`, `GROUP BY`, `UNION`, and read-only `WITH` CTEs while blocking `INSERT`/`UPDATE`/`DELETE`/`DROP`/`ALTER`/`TRUNCATE`, multi-statements, modifying CTEs, MySQL `/*! ... */` comments, `FOR UPDATE`, `INTO OUTFILE`, `SLEEP()`, and system schemas (`mysql`, `information_schema`).
4. **Database Layer (`database.py`)** enforces row caps (`MAX_QUERY_ROWS`), query timeouts (`MAX_EXECUTION_TIME`), `SET TRANSACTION READ ONLY`, and secret masking.

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Get a free Google Gemini API key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) and set it in `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 3. Optional: Set Up Local MySQL (`sql_insight_db`)
The app includes a built-in 1,500-order sample dataset toggle in the sidebar so you can test everything immediately. To connect to your own local MySQL 8.0 server:
```powershell
# Preview sample data stats without connecting to MySQL
.\.venv\Scripts\python.exe database/seed_data.py --dry-run

# Create tables, insert 150 customers / 36 products / 1,500 orders, and create read-only user
.\.venv\Scripts\python.exe database/seed_data.py --reset --setup-readonly-user

# Test read-only MySQL connectivity
.\.venv\Scripts\python.exe database.py
```

### 4. Run the App & Tests
```powershell
# Start Streamlit (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Ask a question from the terminal
.\.venv\Scripts\python.exe agent.py "What are the top 5 products by total revenue?" --in-memory-sample

# Run the automated test suite (66 tests)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Project Structure

```text
├── app.py                      # 5-page Streamlit dashboard & chat UI
├── server.py                   # Local MCP server over stdio
├── agent.py                    # Gemini function-calling + MCP stdio client
├── database.py                 # SQLAlchemy read-only DB manager & schema reflection
├── config.py                   # .env loader with secret masking & stderr logging
├── database/
│   ├── schema.sql              # MySQL schema (customers, products, orders)
│   └── seed_data.py            # Reproducible 1,500-order sample data generator
├── utils/
│   ├── sql_validator.py        # sqlglot AST security validator
│   └── helpers.py              # Formatting, MCP->Gemini schema & Plotly charts
├── tests/
│   ├── test_database.py
│   ├── test_sql_validator.py   # 47 SQL security & valid query tests
│   ├── test_mcp_server.py      # End-to-end stdio MCP subprocess test
│   └── test_agent.py
└── assets/screenshots/         # App screenshots
```

---

## Things I Ran Into & Fixed While Building This

- **MCP `stdio` logging conflict:** Any stray `print()` or log on `stdout` breaks JSON-RPC framing in an MCP `stdio` server, so all logs in `config.py` are routed strictly to `stderr`.
- **MySQL executable comments (`/*!50000 ... */`):** Standard SQL parsers treat these as harmless comments, even though MySQL executes them. Added an explicit pre-parse guard and comment stripping (`comments=False`) in `utils/sql_validator.py`.
- **Thread-safe in-memory SQLite testing:** MCP tools execute on background worker threads, which caused plain `sqlite:///:memory:` to open empty databases per thread until switching to SQLAlchemy `StaticPool`.
- **Accurate truncation reporting:** Applying `LIMIT N` in SQL before `fetchmany(N + 1)` hid whether extra rows existed; capping SQL at `N + 1` while returning strictly `N` rows fixed truncation detection cleanly.
