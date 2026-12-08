"""
Reusable helper utilities for formatting, MCP->Gemini tool schema conversion,
secret masking, and automatic Plotly visualization recommendations.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Modern SaaS color palette that looks crisp in both dark and light themes
CHART_COLORS = [
    "#6366F1",  # Indigo
    "#06B6D4",  # Cyan
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EC4899",  # Pink
    "#8B5CF6",  # Violet
    "#3B82F6",  # Blue
    "#14B8A6",  # Teal
]


def format_currency(value: float | int | None, decimals: int = 2) -> str:
    """Format a numeric amount as USD currency (e.g., `$547,237.27`)."""
    if value is None or pd.isna(value):
        return "$0.00"
    return f"${float(value):,.{decimals}f}"


def format_number(value: float | int | None) -> str:
    """Format an integer or count with thousand separators (e.g., `1,500`)."""
    if value is None or pd.isna(value):
        return "0"
    return f"{int(round(float(value))):,}"


def format_percent(value: float | int | None, include_sign: bool = True) -> str:
    """Format a percentage cleanly (e.g., `+12.4%` or `-3.1%`)."""
    if value is None or pd.isna(value):
        return "0.0%"
    val = float(value)
    if include_sign and val > 0:
        return f"+{val:.1f}%"
    return f"{val:.1f}%"


def mask_secrets(text: str, secrets: list[str | None]) -> str:
    """Replace any sensitive credential strings inside `text` with `***`."""
    masked = str(text or "")
    for secret in secrets:
        if secret and len(secret) >= 4:
            masked = masked.replace(secret, "***")
    return masked


def mcp_tool_to_gemini_declaration(mcp_tool: Any) -> Any:
    """
    Convert an MCP SDK `Tool` object into a `google.genai.types.FunctionDeclaration`
    for the official Google Gemini API (`google-genai`).
    """
    from google.genai import types as genai_types

    if isinstance(mcp_tool, dict):
        name = mcp_tool["name"]
        description = mcp_tool.get("description") or ""
        raw_schema = dict(mcp_tool.get("input_schema") or mcp_tool.get("inputSchema") or {})
    else:
        name = mcp_tool.name
        description = getattr(mcp_tool, "description", None) or ""
        raw_schema = dict(
            getattr(mcp_tool, "input_schema", None)
            or getattr(mcp_tool, "inputSchema", None)
            or {}
        )

    # Strip top-level JSON Schema metadata keys not needed by Gemini
    raw_schema.pop("$schema", None)
    raw_schema.pop("title", None)
    if "type" not in raw_schema:
        raw_schema["type"] = "object"
    if "properties" not in raw_schema:
        raw_schema["properties"] = {}

    return genai_types.FunctionDeclaration(
        name=name,
        description=description,
        parameters_json_schema=raw_schema,
    )


def extract_mcp_tool_payload(call_result: Any) -> dict[str, Any]:
    """Decode structured JSON data from an MCP `CallToolResult`."""
    structured = getattr(call_result, "structured_content", None)
    if isinstance(structured, dict):
        return structured

    content_blocks = getattr(call_result, "content", None) or []
    for block in content_blocks:
        text_val = getattr(block, "text", None)
        if text_val:
            try:
                parsed = json.loads(text_val)
                if isinstance(parsed, dict):
                    return parsed
                return {"success": True, "data": parsed}
            except json.JSONDecodeError:
                return {"success": True, "text": text_val}

    is_error = bool(getattr(call_result, "is_error", False))
    return {"success": not is_error, "error": "Empty response from MCP tool." if is_error else ""}


def _looks_like_time_column(col_name: str, series: pd.Series) -> bool:
    """Detect whether a column represents dates, months, years, or time periods."""
    lower = col_name.lower()
    if any(token in lower for token in ("date", "month", "year", "week", "quarter", "period", "day")):
        return True
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().astype(str).head(5).tolist()
    if sample and all(re.match(r"^\d{4}-\d{2}(-\d{2})?$", s) for s in sample):
        return True
    return False


def suggest_chart_spec(df: pd.DataFrame) -> dict[str, Any] | None:
    """
    Analyze a query result DataFrame and recommend the most helpful Plotly chart.

    Returns a spec dict like `{"chart_type": "bar", "x": "...", "y": "...", "title": "..."}`
    or `None` when the result is better shown purely as a table or KPI (e.g., 0 or 1 rows).
    """
    if df is None or df.empty or len(df) < 2 or len(df.columns) < 2:
        return None

    numeric_cols: list[str] = []
    non_numeric_cols: list[str] = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if not col.lower().endswith("_id") and col.lower() != "id":
                numeric_cols.append(col)
        else:
            non_numeric_cols.append(col)

    if not numeric_cols:
        return None

    preferred_keywords = ("revenue", "sales", "total", "amount", "spend", "value", "orders", "quantity", "count", "avg")
    y_col = numeric_cols[0]
    for kw in preferred_keywords:
        match = next((c for c in numeric_cols if kw in c.lower()), None)
        if match:
            y_col = match
            break

    time_col = next((c for c in df.columns if _looks_like_time_column(c, df[c])), None)
    if time_col and time_col != y_col:
        return {
            "chart_type": "line",
            "x": time_col,
            "y": y_col,
            "title": f"{y_col.replace('_', ' ').title()} Over {time_col.replace('_', ' ').title()}",
        }

    if non_numeric_cols:
        x_col = non_numeric_cols[0]
        if df[x_col].nunique(dropna=True) <= 25:
            return {
                "chart_type": "bar",
                "x": x_col,
                "y": y_col,
                "title": f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}",
            }

    return None


def build_plotly_chart(
    df: pd.DataFrame,
    chart_spec: dict[str, Any],
    theme: str = "dark",
) -> go.Figure | None:
    """Create a polished, interactive Plotly chart from a DataFrame and chart spec."""
    if df is None or df.empty or not chart_spec:
        return None

    chart_type = chart_spec.get("chart_type", "bar")
    x_col = chart_spec.get("x")
    y_col = chart_spec.get("y")
    title = chart_spec.get("title", "")

    if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return None

    is_dark = theme.lower() == "dark"
    template = "plotly_dark" if is_dark else "plotly_white"
    font_color = "#E2E8F0" if is_dark else "#1E293B"
    grid_color = "rgba(148, 163, 184, 0.16)" if is_dark else "rgba(15, 23, 42, 0.08)"

    plot_df = df.copy()

    if chart_type == "line":
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            title=title,
            template=template,
            color_discrete_sequence=[CHART_COLORS[0]],
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=7))
    elif chart_type == "pie":
        fig = px.pie(
            plot_df,
            names=x_col,
            values=y_col,
            hole=0.45,
            title=title,
            template=template,
            color_discrete_sequence=CHART_COLORS,
        )
    elif chart_type == "horizontal_bar":
        fig = px.bar(
            plot_df,
            x=y_col,
            y=x_col,
            orientation="h",
            title=title,
            template=template,
            color=y_col,
            color_continuous_scale=["#38BDF8", "#6366F1"],
        )
        fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
    else:
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            title=title,
            template=template,
            color_discrete_sequence=[CHART_COLORS[0]],
        )

    fig.update_layout(
        height=360,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=font_color, family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=13),
        title=dict(font=dict(size=16, color=font_color), x=0.01),
        margin=dict(l=20, r=20, t=50, b=24),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=grid_color),
        hoverlabel=dict(bgcolor="#1E293B" if is_dark else "#FFFFFF", font_size=13),
    )
    return fig
