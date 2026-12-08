"""
Automated unit & integration tests for `agent.py` (Gemini + MCP) and `utils/helpers.py`.

Runs the REAL MCP `stdio` server (`server.py --in-memory-sample`) end-to-end
with a deterministic stubbed Google Gemini client to verify:
- MCP tool discovery and Gemini FunctionDeclaration schema conversion
- Multi-turn schema inspection -> SQL execution -> verified business insight + chart spec
- SQL error self-correction and empty result-set handling
- Missing API key, empty question, and 429 rate-limit error handling
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
from google.genai import errors as genai_errors

from agent import AgentResponse, SQLInsightAgent
from config import Settings
from utils.helpers import (
    build_plotly_chart,
    format_currency,
    format_number,
    format_percent,
    mask_secrets,
    mcp_tool_to_gemini_declaration,
    suggest_chart_spec,
)


# ---------------------------------------------------------------------------
# Helper Unit Tests
# ---------------------------------------------------------------------------

def test_formatting_and_secret_masking() -> None:
    assert format_currency(547237.27) == "$547,237.27"
    assert format_number(1500) == "1,500"
    assert format_percent(12.34) == "+12.3%"
    assert format_percent(-4.56) == "-4.6%"
    assert mask_secrets("Key AIzaSy12345 failed with pwd_secret", ["AIzaSy12345", "pwd_secret"]) == (
        "Key *** failed with ***"
    )


def test_mcp_tool_to_gemini_declaration_conversion() -> None:
    fake_tool = SimpleNamespace(
        name="run_sql_query",
        description="Execute read-only SQL",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    decl = mcp_tool_to_gemini_declaration(fake_tool)
    assert decl.name == "run_sql_query"
    assert decl.description == "Execute read-only SQL"
    assert decl.parameters_json_schema["properties"]["query"]["type"] == "string"


def test_suggest_and_build_plotly_charts() -> None:
    # Time-series DataFrame -> line chart
    ts_df = pd.DataFrame(
        {"order_month": ["2026-01", "2026-02", "2026-03"], "total_revenue": [12000.0, 10500.0, 15200.0]}
    )
    ts_spec = suggest_chart_spec(ts_df)
    assert ts_spec is not None
    assert ts_spec["chart_type"] == "line"
    assert build_plotly_chart(ts_df, ts_spec, theme="dark") is not None

    # Categorical DataFrame -> bar chart
    cat_df = pd.DataFrame(
        {"category": ["Electronics", "Audio", "Accessories"], "total_revenue": [150000.0, 95000.0, 72000.0]}
    )
    cat_spec = suggest_chart_spec(cat_df)
    assert cat_spec is not None
    assert cat_spec["chart_type"] == "bar"
    assert build_plotly_chart(cat_df, cat_spec, theme="light") is not None

    # Single-row KPI -> no chart needed
    kpi_df = pd.DataFrame({"total_revenue": [547237.27], "total_orders": [1500]})
    assert suggest_chart_spec(kpi_df) is None


# ---------------------------------------------------------------------------
# Deterministic Stub Gemini Client for Testing the Real MCP Loop
# ---------------------------------------------------------------------------

class _StubGeminiModels:
    """Replays scripted Gemini function-calling responses for automated tests."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _StubGeminiClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = _StubGeminiModels(responses)


def _test_settings(api_key: str = "AIzaSy-test-key-0000") -> Settings:
    return Settings(
        gemini_api_key=api_key,
        gemini_model="gemini-2.5-flash",
        db_host="127.0.0.1",
        db_port=3306,
        db_name="sql_insight_db",
        db_user="sql_insight_ro",
        db_password="secret_test_password",
        max_query_rows=200,
        query_timeout_seconds=15,
    )


def test_agent_missing_api_key_returns_helpful_error() -> None:
    agent = SQLInsightAgent(settings=_test_settings(api_key="your_gemini_api_key_here"))
    result = agent.ask_sync("What is total revenue?")
    assert result.success is False
    assert "GEMINI_API_KEY" in result.answer


def test_agent_handles_empty_question() -> None:
    agent = SQLInsightAgent(settings=_test_settings())
    result = agent.ask_sync("   ")
    assert result.success is False
    assert "empty" in (result.error or "").lower()


def test_gemini_full_mcp_tool_loop_with_real_stdio_server() -> None:
    """
    Runs the REAL MCP stdio server (`server.py --in-memory-sample`) driven by
    Gemini's multi-turn function-calling loop:
      Round 1: Gemini calls `get_database_schema`
      Round 2: Gemini calls `run_sql_query` (revenue by category)
      Round 3: Gemini returns final verified business summary
    """
    round1 = SimpleNamespace(
        function_calls=[SimpleNamespace(name="get_database_schema", args={})],
        candidates=[],
        text="",
    )
    sql = (
        "SELECT p.category, COUNT(o.order_id) AS order_count, "
        "ROUND(SUM(o.quantity * p.price), 2) AS total_revenue "
        "FROM orders o JOIN products p ON o.product_id = p.product_id "
        "GROUP BY p.category ORDER BY total_revenue DESC"
    )
    round2 = SimpleNamespace(
        function_calls=[SimpleNamespace(name="run_sql_query", args={"query": sql})],
        candidates=[],
        text="",
    )
    round3 = SimpleNamespace(
        function_calls=[],
        candidates=[],
        text="Here is the verified revenue breakdown across all 6 product categories.",
    )

    stub_gemini = _StubGeminiClient([round1, round2, round3])
    agent = SQLInsightAgent(
        settings=_test_settings(),
        gemini_client=stub_gemini,
        use_sample_db=True,
    )

    result: AgentResponse = agent.ask_sync("Show revenue by product category")
    assert result.success is True
    assert result.sql_query is not None
    assert "GROUP BY" in result.sql_query.upper()
    assert result.row_count == 6
    assert sum(r["order_count"] for r in result.rows) == 1500
    assert result.chart_spec is not None
    assert result.chart_spec["chart_type"] == "bar"
    assert [tc["tool_name"] for tc in result.tool_calls] == ["get_database_schema", "run_sql_query"]

    # Confirm all 3 real MCP tools were passed to Gemini
    sent_decls = stub_gemini.models.calls[0]["config"].tools[0].function_declarations
    assert sorted(d.name for d in sent_decls) == [
        "get_database_schema",
        "get_table_details",
        "run_sql_query",
    ]


def test_agent_recovers_from_sql_error_and_handles_empty_results() -> None:
    """
    Verifies SQL error recovery and clean 0-row result handling over real MCP stdio.
    """
    round1_bad = SimpleNamespace(
        function_calls=[
            SimpleNamespace(name="run_sql_query", args={"query": "SELECT * FROM nonexistent_table_xyz"})
        ],
        candidates=[],
        text="",
    )
    round2_empty = SimpleNamespace(
        function_calls=[
            SimpleNamespace(name="run_sql_query", args={"query": "SELECT * FROM customers WHERE city = 'Atlantis'"})
        ],
        candidates=[],
        text="",
    )
    round3_final = SimpleNamespace(
        function_calls=[],
        candidates=[],
        text="No customers were found in Atlantis.",
    )

    stub_gemini = _StubGeminiClient([round1_bad, round2_empty, round3_final])
    agent = SQLInsightAgent(
        settings=_test_settings(),
        gemini_client=stub_gemini,
        use_sample_db=True,
    )

    result = agent.ask_sync("Show customers in Atlantis")
    assert result.success is True
    assert result.row_count == 0
    assert result.chart_spec is None
    assert len(result.all_sql_queries) == 2
    assert result.tool_calls[0]["success"] is False
    assert result.tool_calls[1]["success"] is True


def test_gemini_handles_rate_limit_gracefully() -> None:
    rate_err = genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}})
    stub_gemini = _StubGeminiClient([rate_err])
    agent = SQLInsightAgent(
        settings=_test_settings(),
        gemini_client=stub_gemini,
        use_sample_db=True,
    )

    result = agent.ask_sync("Top 5 products by revenue")
    assert result.success is False
    assert "rate limit" in result.answer.lower()
