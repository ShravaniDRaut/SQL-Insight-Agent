"""
End-to-end integration tests for the real MCP server (`server.py`) over stdio.

Spawns `server.py --in-memory-sample` as an actual subprocess and communicates
with it through the official MCP Python SDK `stdio_client` + `ClientSession`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = PROJECT_ROOT / "server.py"


def _extract_tool_json(call_result: Any) -> dict[str, Any]:
    """Decode structured JSON payload from an MCP CallToolResult."""
    # MCP v2 may return structured_content or text content blocks
    structured = getattr(call_result, "structured_content", None)
    if isinstance(structured, dict):
        return structured

    for block in getattr(call_result, "content", []) or []:
        text_val = getattr(block, "text", None)
        if text_val:
            return json.loads(text_val)
    raise AssertionError(f"Could not decode JSON from MCP tool result: {call_result!r}")


async def _run_mcp_stdio_session() -> dict[str, Any]:
    """Connect to `server.py` over stdio and exercise all 3 MCP tools + security checks."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT), "--in-memory-sample"],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 1. Discover exposed tools
            tools_result = await session.list_tools()
            tool_names = sorted(t.name for t in tools_result.tools)

            # 2. Call get_database_schema()
            schema_res = _extract_tool_json(
                await session.call_tool("get_database_schema", {})
            )

            # 3. Call get_table_details("products")
            table_res = _extract_tool_json(
                await session.call_tool(
                    "get_table_details", {"table_name": "products", "sample_limit": 3}
                )
            )

            # 4. Call run_sql_query() with a valid analytical JOIN + GROUP BY query
            query_res = _extract_tool_json(
                await session.call_tool(
                    "run_sql_query",
                    {
                        "query": (
                            "SELECT p.category, COUNT(o.order_id) AS orders_count, "
                            "ROUND(SUM(o.quantity * p.price), 2) AS revenue "
                            "FROM orders o JOIN products p ON o.product_id = p.product_id "
                            "GROUP BY p.category ORDER BY revenue DESC"
                        )
                    },
                )
            )

            # 5. Call run_sql_query() with a blocked destructive statement
            blocked_res = _extract_tool_json(
                await session.call_tool(
                    "run_sql_query", {"query": "DROP TABLE orders"}
                )
            )

            # 6. Call run_sql_query() with a blocked multi-statement injection
            multi_res = _extract_tool_json(
                await session.call_tool(
                    "run_sql_query",
                    {"query": "SELECT * FROM customers; DELETE FROM orders;"},
                )
            )

            return {
                "tool_names": tool_names,
                "schema_res": schema_res,
                "table_res": table_res,
                "query_res": query_res,
                "blocked_res": blocked_res,
                "multi_res": multi_res,
            }


def test_mcp_server_stdio_end_to_end() -> None:
    """Verify real stdio MCP server discovers tools, runs queries, and blocks attacks."""
    results = asyncio.run(_run_mcp_stdio_session())

    assert results["tool_names"] == [
        "get_database_schema",
        "get_table_details",
        "run_sql_query",
    ]

    schema = results["schema_res"]
    assert schema["success"] is True
    assert schema["table_count"] == 3
    table_counts = {t["table_name"]: t["row_count"] for t in schema["tables"]}
    assert table_counts == {"customers": 150, "products": 36, "orders": 1500}

    table_details = results["table_res"]
    assert table_details["success"] is True
    assert table_details["table_name"] == "products"
    assert len(table_details["sample_rows"]) == 3

    query = results["query_res"]
    assert query["success"] is True
    assert query["row_count"] == 6
    assert sum(row["orders_count"] for row in query["rows"]) == 1500

    blocked = results["blocked_res"]
    assert blocked["success"] is False
    assert blocked["blocked"] is True

    multi = results["multi_res"]
    assert multi["success"] is False
    assert multi["blocked"] is True
