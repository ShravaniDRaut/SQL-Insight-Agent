"""
MCP Client and Google Gemini AI Agent Orchestrator.

Connects to our local `server.py` MCP server over `stdio`, discovers the
approved database tools dynamically, and runs an agentic tool-calling loop with
Google Gemini via the official `google-genai` Python SDK.

Architecture flow:
    User Question
        -> SQLInsightAgent (agent.py)
        -> Google Gemini API (Function Calling with MCP tool schemas)
        -> MCP ClientSession (stdio)
        -> MCP Server (server.py) -> AST SQL Validator -> MySQL (read-only)
        -> Structured JSON results -> Gemini analyzes real rows
        -> AgentResponse (answer + SQL + DataFrame rows + chart spec)
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import pandas as pd
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from mcp import ClientSession, StdioServerParameters, stdio_client

from config import Settings, configure_logging, get_settings
from utils.helpers import (
    extract_mcp_tool_payload,
    mask_secrets,
    mcp_tool_to_gemini_declaration,
    suggest_chart_spec,
)

logger = configure_logging()

PROJECT_ROOT = Path(__file__).resolve().parent
SERVER_SCRIPT = PROJECT_ROOT / "server.py"

SYSTEM_PROMPT = """You are a senior business data analyst and SQL expert connected to a MySQL analytics database (`sql_insight_db`) through approved read-only Model Context Protocol (MCP) tools.

Follow these strict rules on every question:
1. Schema first: If you have not yet seen the schema in this conversation, call `get_database_schema` first (and `get_table_details` if you want to confirm sample values or exact category/city spellings).
2. Read-only SQL only: Generate a single valid MySQL `SELECT` query (CTEs with `WITH`, `JOIN`s, `GROUP BY`, window functions, and `ORDER BY` are encouraged). Never attempt `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, or multiple statements.
3. Accurate business math: In `sql_insight_db`, line-item revenue is `orders.quantity * products.price`. Round monetary outputs to 2 decimal places (`ROUND(..., 2)`) and use clear column aliases (`total_revenue`, `order_count`, `avg_order_value`, `month`, etc.) so results display cleanly in tables and charts.
4. Self-correction: If `run_sql_query` returns a SQL error, inspect the error message, fix your query, and retry cleanly.
5. Zero hallucination: NEVER invent numbers, trends, or reasons not supported by actual rows returned from `run_sql_query`. If a query returns 0 rows, clearly tell the user that no matching records were found.
6. Clear business insights: Present your final answer in concise, beginner-friendly business English with exact figures, bullet points for key takeaways, and comparisons (e.g., percentages, top performers, month-over-month changes, or unusual spikes/dips when present in the data).
"""


@dataclass
class AgentResponse:
    """Structured result returned by `SQLInsightAgent.ask()`."""

    success: bool
    question: str
    answer: str
    sql_query: str | None = None
    all_sql_queries: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: float | None = None
    chart_spec: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    error: str | None = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert query result rows into a Pandas DataFrame."""
        if not self.columns:
            return pd.DataFrame()
        return pd.DataFrame(self.rows, columns=self.columns)


class MCPDatabaseClient:
    """Async MCP client that launches `server.py` over `stdio` and calls its tools."""

    def __init__(
        self,
        server_script: Path = SERVER_SCRIPT,
        use_sample_db: bool = False,
        python_executable: str | None = None,
    ) -> None:
        self.server_script = Path(server_script)
        self.use_sample_db = use_sample_db
        self.python_executable = python_executable or sys.executable

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        """Open an initialized MCP `ClientSession` connected to `server.py`."""
        args = [str(self.server_script)]
        if self.use_sample_db:
            args.append("--in-memory-sample")

        params = StdioServerParameters(
            command=self.python_executable,
            args=args,
            cwd=str(PROJECT_ROOT),
        )

        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client_session:
                await client_session.initialize()
                yield client_session

    async def list_gemini_declarations(self, session: ClientSession) -> list[Any]:
        """Discover all MCP tools and format them as Gemini FunctionDeclarations."""
        tools_result = await session.list_tools()
        return [mcp_tool_to_gemini_declaration(t) for t in tools_result.tools]

    async def call_tool(
        self,
        session: ClientSession,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke an MCP tool by name and return its decoded JSON payload."""
        raw_result = await session.call_tool(tool_name, tool_args or {})
        return extract_mcp_tool_payload(raw_result)


class SQLInsightAgent:
    """
    Coordinates Google Gemini AI and the local MCP Database Server to answer
    natural-language business questions with verified SQL and visualizations.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        mcp_client: MCPDatabaseClient | None = None,
        gemini_client: Any | None = None,
        use_sample_db: bool = False,
        max_tool_rounds: int = 8,
    ) -> None:
        self.settings = settings or get_settings()
        self.mcp_client = mcp_client or MCPDatabaseClient(use_sample_db=use_sample_db)
        self._gemini_client = gemini_client
        self.max_tool_rounds = max(1, min(max_tool_rounds, 15))

    def _get_gemini_client(self) -> Any:
        """Lazily initialize the official Google GenAI SDK client."""
        if self._gemini_client is not None:
            return self._gemini_client

        if not self.settings.has_gemini_key():
            raise ValueError(
                "GEMINI_API_KEY is missing or still set to a placeholder in `.env`. "
                "Get a free API key at https://aistudio.google.com/apikey and add it to `.env`."
            )

        self._gemini_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._gemini_client

    def _mask(self, text: str) -> str:
        """Mask API keys and database passwords before returning or logging errors."""
        return mask_secrets(
            text,
            [self.settings.gemini_api_key, self.settings.db_password],
        )

    @staticmethod
    def _build_gemini_contents(
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> list[genai_types.Content]:
        """Build Gemini `Content` history list with recent Q&A turns."""
        contents: list[genai_types.Content] = []
        if conversation_history:
            for item in conversation_history[-6:]:
                role = item.get("role")
                text_val = (item.get("content") or "").strip()
                if role in ("user", "assistant") and text_val:
                    gemini_role = "model" if role == "assistant" else "user"
                    contents.append(
                        genai_types.Content(
                            role=gemini_role,
                            parts=[genai_types.Part.from_text(text=text_val)],
                        )
                    )
        contents.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=question.strip())],
            )
        )
        return contents

    async def ask(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """
        Answer a natural-language business question end-to-end:
        1. Connect to our local MCP server over `stdio`.
        2. Discover MCP tools and send the question + tools to Google Gemini.
        3. Execute every tool call Gemini requests through the MCP server.
        4. Return Gemini's verified business insight + SQL + rows + chart spec.
        """
        model_name = self.settings.gemini_model
        clean_question = (question or "").strip()

        if not clean_question:
            return AgentResponse(
                success=False,
                question="",
                answer="Please enter a business question to analyze.",
                error="Question cannot be empty.",
                model=model_name,
            )

        try:
            gemini_client = self._get_gemini_client()
        except ValueError as exc:
            return AgentResponse(
                success=False,
                question=clean_question,
                answer=str(exc),
                error=str(exc),
                model=model_name,
            )

        contents = self._build_gemini_contents(clean_question, conversation_history)
        tool_calls_log: list[dict[str, Any]] = []
        executed_queries: list[str] = []
        last_sql_result: dict[str, Any] | None = None

        try:
            async with self.mcp_client.session() as mcp_session:
                declarations = await self.mcp_client.list_gemini_declarations(mcp_session)
                gemini_tool = genai_types.Tool(function_declarations=declarations)
                gen_config = genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=[gemini_tool],
                    temperature=0.1,
                )

                logger.info(
                    "Connected to MCP server; discovered %d tools: %s",
                    len(declarations),
                    [d.name for d in declarations],
                )

                for round_idx in range(1, self.max_tool_rounds + 1):
                    logger.info("Gemini reasoning round %d/%d", round_idx, self.max_tool_rounds)
                    try:
                        response = gemini_client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=gen_config,
                        )
                    except genai_errors.APIError as exc:
                        safe_err = self._mask(str(exc))
                        code = getattr(exc, "code", None)
                        if code == 429:
                            msg = (
                                "Google Gemini free-tier rate limit reached. "
                                "Please wait a few seconds and try your question again."
                            )
                        elif code in (400, 401, 403) and "key" in safe_err.lower():
                            msg = (
                                "Google Gemini API key authentication failed. Check that `GEMINI_API_KEY` "
                                "in `.env` is valid (get a free key at https://aistudio.google.com/apikey)."
                            )
                        else:
                            msg = f"Google Gemini API returned an error (HTTP {code or 'unknown'}). Please retry."
                        logger.error("Gemini API error: %s", safe_err)
                        return AgentResponse(
                            success=False,
                            question=clean_question,
                            answer=msg,
                            error=safe_err,
                            tool_calls=tool_calls_log,
                            model=model_name,
                        )

                    function_calls = list(getattr(response, "function_calls", None) or [])

                    if not function_calls:
                        final_answer = (getattr(response, "text", None) or "").strip()
                        if not final_answer:
                            final_answer = "I completed the analysis, but no text summary was generated."
                        return self._build_final_response(
                            question=clean_question,
                            answer=final_answer,
                            executed_queries=executed_queries,
                            last_sql_result=last_sql_result,
                            tool_calls_log=tool_calls_log,
                            model_name=model_name,
                        )

                    # Append model's function-call turn to conversation contents
                    candidates = getattr(response, "candidates", None) or []
                    if candidates and getattr(candidates[0], "content", None) is not None:
                        contents.append(candidates[0].content)
                    else:
                        fc_parts = [
                            genai_types.Part.from_function_call(
                                name=fc.name,
                                args=dict(getattr(fc, "args", None) or {}),
                            )
                            for fc in function_calls
                        ]
                        contents.append(genai_types.Content(role="model", parts=fc_parts))

                    # Execute each requested MCP tool and feed JSON responses back to Gemini
                    response_parts: list[genai_types.Part] = []
                    for fc in function_calls:
                        tool_name = fc.name
                        tool_input = dict(getattr(fc, "args", None) or {})

                        logger.info("Executing MCP tool `%s`", tool_name)
                        payload = await self.mcp_client.call_tool(
                            mcp_session, tool_name, tool_input
                        )

                        tool_calls_log.append(
                            {
                                "round": round_idx,
                                "tool_name": tool_name,
                                "arguments": tool_input,
                                "success": bool(payload.get("success", True)),
                                "row_count": payload.get("row_count"),
                                "error": payload.get("error"),
                            }
                        )

                        if tool_name == "run_sql_query":
                            sql_text = payload.get("query") or tool_input.get("query", "")
                            if sql_text:
                                executed_queries.append(sql_text)
                            if payload.get("success"):
                                last_sql_result = payload

                        safe_payload = json.loads(json.dumps(payload, default=str))
                        response_parts.append(
                            genai_types.Part.from_function_response(
                                name=tool_name,
                                response=safe_payload,
                            )
                        )

                    contents.append(genai_types.Content(role="user", parts=response_parts))

                return self._build_final_response(
                    question=clean_question,
                    answer=(
                        "I reached the maximum number of tool steps for this question. "
                        "Please try narrowing your question or breaking it into two parts."
                    ),
                    executed_queries=executed_queries,
                    last_sql_result=last_sql_result,
                    tool_calls_log=tool_calls_log,
                    model_name=model_name,
                )

        except Exception as exc:
            safe_err = self._mask(str(exc))
            logger.error("Unexpected error in SQLInsightAgent.ask: %s", safe_err)
            return AgentResponse(
                success=False,
                question=clean_question,
                answer=(
                    "An unexpected error occurred while running the SQL Insight Agent. "
                    f"Details: {safe_err}"
                ),
                error=safe_err,
                tool_calls=tool_calls_log,
                model=model_name,
            )

    def _build_final_response(
        self,
        question: str,
        answer: str,
        executed_queries: list[str],
        last_sql_result: dict[str, Any] | None,
        tool_calls_log: list[dict[str, Any]],
        model_name: str,
    ) -> AgentResponse:
        """Assemble the final `AgentResponse`, including DataFrame chart recommendation."""
        sql_query: str | None = None
        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        row_count = 0
        truncated = False
        exec_ms: float | None = None
        chart_spec: dict[str, Any] | None = None

        if last_sql_result:
            sql_query = last_sql_result.get("query")
            columns = list(last_sql_result.get("columns") or [])
            rows = list(last_sql_result.get("rows") or [])
            row_count = int(last_sql_result.get("row_count", len(rows)))
            truncated = bool(last_sql_result.get("truncated", False))
            exec_ms = last_sql_result.get("execution_time_ms")
            if rows and columns:
                df = pd.DataFrame(rows, columns=columns)
                chart_spec = suggest_chart_spec(df)
        elif executed_queries:
            sql_query = executed_queries[-1]

        return AgentResponse(
            success=True,
            question=question,
            answer=answer,
            sql_query=sql_query,
            all_sql_queries=executed_queries,
            columns=columns,
            rows=rows,
            row_count=row_count,
            truncated=truncated,
            execution_time_ms=exec_ms,
            chart_spec=chart_spec,
            tool_calls=tool_calls_log,
            model=model_name,
        )

    def ask_sync(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """Synchronous wrapper around `ask()` for Streamlit and CLI scripts."""
        return asyncio.run(self.ask(question, conversation_history=conversation_history))

    def generate_dashboard_insights(self, metrics_snapshot: dict[str, Any]) -> dict[str, Any]:
        """
        Generate executive business insights for the Overview Dashboard strictly
        from pre-computed SQL metrics (no invented numbers).
        """
        try:
            gemini_client = self._get_gemini_client()
        except ValueError as exc:
            return {"success": False, "insights": "", "error": str(exc)}

        prompt = (
            "Below is a JSON snapshot of verified SQL query metrics from `sql_insight_db`. "
            "Write 4-5 concise, executive-ready bullet points highlighting:\n"
            "- Overall revenue & average order value performance\n"
            "- Top-performing product categories and cities\n"
            "- Month-over-month momentum and any unusual spikes or dips visible in the monthly trend\n"
            "- One actionable recommendation grounded strictly in the data.\n\n"
            "Do NOT invent any numbers outside this JSON:\n"
            f"{json.dumps(metrics_snapshot, indent=2, default=str)}"
        )

        try:
            response = gemini_client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=(
                        "You are an executive business intelligence analyst. "
                        "Summarize verified SQL metrics clearly, concisely, and accurately."
                    ),
                    temperature=0.2,
                ),
            )
            return {
                "success": True,
                "insights": (getattr(response, "text", None) or "").strip(),
                "model": self.settings.gemini_model,
            }
        except genai_errors.APIError as exc:
            safe_err = self._mask(str(exc))
            logger.error("Dashboard insight generation failed: %s", safe_err)
            return {"success": False, "insights": "", "error": safe_err}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ask the Gemini SQL Insight Agent a business question.")
    parser.add_argument("question", nargs="?", default="What are the top 5 products by total revenue?")
    parser.add_argument(
        "--in-memory-sample",
        action="store_true",
        help="Run the MCP server against the in-memory sample dataset instead of live MySQL.",
    )
    cli_args = parser.parse_args()

    agent = SQLInsightAgent(use_sample_db=cli_args.in_memory_sample)
    result = agent.ask_sync(cli_args.question)
    print(f"\nModel: {result.model} | Success: {result.success}")
    if result.sql_query:
        print(f"\nGenerated SQL:\n{result.sql_query}")
    print(f"\nAnswer:\n{result.answer}")
    if result.row_count:
        print(f"\nRows returned: {result.row_count} (chart suggestion: {result.chart_spec})")
