"""
Gemini-Connected SQL Insight Agent (MCP) — Streamlit Web Application.

Modern, rock-solid SaaS analytics dashboard and natural-language AI SQL
assistant powered by:
- Streamlit (interactive 5-page UI with stable Dark & Light themes)
- Google Gemini Free Tier API (`google-genai` SDK)
- Model Context Protocol (MCP) over local stdio (`server.py` + `agent.py`)
- SQLAlchemy + PyMySQL + sqlglot AST validation (`database.py`)
- Pandas + Plotly for interactive visualizations

Pages:
  1. Overview Dashboard
  2. AI SQL Assistant
  3. Query History
  4. Database Explorer
  5. About Project

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import socket
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import AgentResponse, SQLInsightAgent
from config import Settings, get_settings
from database import DatabaseManager
from server import _create_in_memory_sample_db
from utils.helpers import (
    CHART_COLORS,
    build_plotly_chart,
    format_currency,
    format_number,
    format_percent,
)


# ---------------------------------------------------------------------------
# Page Configuration & Session State
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SQL Insight Agent — Gemini + MCP",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_QUESTIONS = [
    "What is our total revenue, total orders, and average order value?",
    "Show monthly sales trends and month-over-month revenue growth.",
    "Which are the top 5 best-selling products by total revenue?",
    "Compare revenue and order volume across all product categories.",
    "Which cities generate the highest revenue and average order value?",
    "Who are our top 10 customers by total spend and order count?",
    "Are there any unusual sales spikes or dips in our monthly orders?",
]

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


@st.cache_data(ttl=30, show_spinner=False)
def _is_mysql_port_open(host: str, port: int) -> bool:
    """Fast 0.4s TCP check so the UI never freezes on load when MySQL is stopped."""
    try:
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def init_session_state(settings: Settings) -> None:
    """Initialize persistent Streamlit session state keys safely."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "Dark"
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "query_history" not in st.session_state:
        st.session_state["query_history"] = []
    if "dashboard_ai_insights" not in st.session_state:
        st.session_state["dashboard_ai_insights"] = None
    if "pending_question" not in st.session_state:
        st.session_state["pending_question"] = None
    if "use_sample_db" not in st.session_state:
        # Auto-select Live MySQL when port is open & credentials exist; else smooth Sample mode
        mysql_ready = settings.has_db_credentials() and _is_mysql_port_open(
            settings.db_host, settings.db_port
        )
        st.session_state["use_sample_db"] = not mysql_ready


# ---------------------------------------------------------------------------
# Stable Dark & Light SaaS Theme CSS
# ---------------------------------------------------------------------------

def inject_theme_css(theme: str) -> None:
    """Inject consistent, flicker-free SaaS CSS for both Dark and Light themes."""
    is_dark = theme == "Dark"

    bg = "#0B1120" if is_dark else "#F8FAFC"
    sidebar_bg = "#0F172A" if is_dark else "#FFFFFF"
    card_bg = "#111827" if is_dark else "#FFFFFF"
    input_bg = "#1E293B" if is_dark else "#FFFFFF"
    card_border = "rgba(148, 163, 184, 0.20)" if is_dark else "rgba(15, 23, 42, 0.12)"
    text_primary = "#F1F5F9" if is_dark else "#0F172A"
    text_muted = "#94A3B8" if is_dark else "#475569"
    btn_bg = "#1E293B" if is_dark else "#F1F5F9"
    btn_hover = "#334155" if is_dark else "#E2E8F0"
    badge_bg = "rgba(99, 102, 241, 0.18)" if is_dark else "rgba(99, 102, 241, 0.10)"
    badge_text = "#A5B4FC" if is_dark else "#4338CA"
    positive_bg = "rgba(16, 185, 129, 0.15)" if is_dark else "rgba(16, 185, 129, 0.12)"
    positive_text = "#34D399" if is_dark else "#047857"
    negative_bg = "rgba(239, 68, 68, 0.15)" if is_dark else "rgba(239, 68, 68, 0.10)"
    negative_text = "#F87171" if is_dark else "#B91C1C"

    st.markdown(
        f"""
        <style>
        /* Main canvas & header consistency */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background-color: {bg} !important;
            color: {text_primary} !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: {bg} !important;
            border-bottom: 1px solid {card_border};
        }}
        [data-testid="stBottom"],
        [data-testid="stBottomBlockContainer"] {{
            background-color: {bg} !important;
        }}
        .block-container {{
            padding-top: 3.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg} !important;
            border-right: 1px solid {card_border};
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {{
            color: {text_primary} !important;
        }}

        /* Base typography */
        h1, h2, h3, h4, p, li, label, .stMarkdown {{
            color: {text_primary};
        }}
        .stCaption, small {{
            color: {text_muted} !important;
        }}

        /* Inputs, textareas, selectboxes, expanders, inline code */
        input, textarea, [data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            color: {text_primary} !important;
            border-color: {card_border} !important;
        }}
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] > div > div {{
            background-color: {input_bg} !important;
            border-color: {card_border} !important;
            color: {text_primary} !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: {input_bg} !important;
            color: {text_primary} !important;
        }}
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] details summary {{
            background-color: {card_bg} !important;
            color: {text_primary} !important;
            border-color: {card_border} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {{
            color: {text_primary} !important;
            fill: {text_primary} !important;
        }}
        code {{
            background-color: {badge_bg} !important;
            color: {badge_text} !important;
            padding: 0.12rem 0.4rem !important;
            border-radius: 6px !important;
        }}

        /* Secondary buttons */
        .stButton > button[kind="secondary"] {{
            background-color: {btn_bg} !important;
            color: {text_primary} !important;
            border: 1px solid {card_border} !important;
            border-radius: 10px !important;
        }}
        .stButton > button[kind="secondary"]:hover {{
            background-color: {btn_hover} !important;
            border-color: #6366F1 !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: #6366F1 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: #4F46E5 !important;
        }}

        /* Custom SaaS components */
        .page-header {{
            padding: 0.2rem 0 1rem 0;
            border-bottom: 1px solid {card_border};
            margin-bottom: 1.25rem;
        }}
        .page-title {{
            font-size: 1.8rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: {text_primary};
        }}
        .page-subtitle {{
            color: {text_muted};
            font-size: 0.95rem;
            margin-top: 0.3rem;
        }}
        .kpi-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            min-height: 122px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, {"0.20" if is_dark else "0.04"});
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.7rem;
            font-weight: 700;
            color: {text_primary};
            line-height: 1.2;
        }}
        .kpi-delta {{
            display: inline-block;
            margin-top: 0.5rem;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .delta-pos {{ background: {positive_bg}; color: {positive_text}; }}
        .delta-neg {{ background: {negative_bg}; color: {negative_text}; }}
        .delta-neutral {{ background: {badge_bg}; color: {badge_text}; }}

        .chart-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 0.5rem 0.75rem 0.25rem 0.75rem;
            margin-bottom: 1rem;
        }}
        .insight-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-left: 4px solid #6366F1;
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            margin-top: 0.65rem;
            line-height: 1.6;
            color: {text_primary};
        }}
        .pill-badge {{
            display: inline-block;
            background: {badge_bg};
            color: {badge_text};
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }}
        .status-ok {{ color: #10B981 !important; font-weight: 600; }}
        .status-warn {{ color: #F59E0B !important; font-weight: 600; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent SaaS page title banner."""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-title">{title}</div>
            <div class="page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta_text: str, tone: str = "neutral") -> None:
    """Render a fixed-height SaaS KPI metric card."""
    delta_cls = {
        "positive": "delta-pos",
        "negative": "delta-neg",
        "neutral": "delta-neutral",
    }.get(tone, "delta-neutral")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta {delta_cls}">{delta_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Database Resource & Cached Dashboard Analytics Queries
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_live_db_manager() -> DatabaseManager:
    """Create a pooled SQLAlchemy DatabaseManager for live MySQL."""
    return DatabaseManager(settings=get_settings(reload_env=True))


@st.cache_resource(show_spinner=False)
def get_sample_db_manager() -> DatabaseManager:
    """Create an in-memory seeded DatabaseManager (150 customers, 36 products, 1,500 orders)."""
    return _create_in_memory_sample_db()


def get_active_db(use_sample_db: bool) -> DatabaseManager:
    """Return the active DatabaseManager based on user mode selection."""
    return get_sample_db_manager() if use_sample_db else get_live_db_manager()


def _month_sql_expr(dialect_name: str) -> str:
    """Return dialect-appropriate YYYY-MM month grouping expression."""
    if dialect_name == "sqlite":
        return "strftime('%Y-%m', o.order_date)"
    return "DATE_FORMAT(o.order_date, '%Y-%m')"


def load_dashboard_data(db: DatabaseManager) -> dict[str, Any]:
    """Execute verified read-only SQL queries powering the Overview Dashboard."""
    month_expr = _month_sql_expr(db.dialect_name)

    kpi_sql = """
        SELECT
            ROUND(COALESCE(SUM(o.quantity * p.price), 0), 2) AS total_revenue,
            COUNT(o.order_id) AS total_orders,
            COUNT(DISTINCT o.customer_id) AS active_customers,
            ROUND(COALESCE(AVG(o.quantity * p.price), 0), 2) AS avg_order_value
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
    """
    cust_count_sql = "SELECT COUNT(*) AS total_customers FROM customers"

    monthly_sql = f"""
        SELECT
            {month_expr} AS sales_month,
            COUNT(o.order_id) AS order_count,
            SUM(o.quantity) AS units_sold,
            ROUND(SUM(o.quantity * p.price), 2) AS total_revenue
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        GROUP BY {month_expr}
        ORDER BY sales_month ASC
    """

    top_products_sql = """
        SELECT
            p.product_name,
            p.category,
            SUM(o.quantity) AS units_sold,
            ROUND(SUM(o.quantity * p.price), 2) AS total_revenue
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        GROUP BY p.product_id, p.product_name, p.category
        ORDER BY total_revenue DESC
        LIMIT 10
    """

    category_sql = """
        SELECT
            p.category,
            COUNT(o.order_id) AS order_count,
            SUM(o.quantity) AS units_sold,
            ROUND(SUM(o.quantity * p.price), 2) AS total_revenue
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        GROUP BY p.category
        ORDER BY total_revenue DESC
    """

    city_sql = """
        SELECT
            c.city,
            COUNT(DISTINCT c.customer_id) AS customer_count,
            COUNT(o.order_id) AS order_count,
            ROUND(SUM(o.quantity * p.price), 2) AS total_revenue,
            ROUND(AVG(o.quantity * p.price), 2) AS avg_order_value
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN products p ON o.product_id = p.product_id
        GROUP BY c.city
        ORDER BY total_revenue DESC
    """

    kpi_df, kpi_meta = db.query_to_dataframe(kpi_sql, max_rows=5)
    if not kpi_meta.get("success"):
        return {"success": False, "error": kpi_meta.get("error", "Failed to load dashboard KPIs.")}

    cust_df, _ = db.query_to_dataframe(cust_count_sql, max_rows=5)
    monthly_df, _ = db.query_to_dataframe(monthly_sql, max_rows=100)
    top_products_df, _ = db.query_to_dataframe(top_products_sql, max_rows=15)
    category_df, _ = db.query_to_dataframe(category_sql, max_rows=30)
    city_df, _ = db.query_to_dataframe(city_sql, max_rows=50)

    kpi_row = kpi_df.iloc[0].to_dict() if not kpi_df.empty else {}
    total_customers = int(cust_df.iloc[0]["total_customers"]) if not cust_df.empty else 0

    mom_rev_pct = None
    mom_ord_pct = None
    latest_month = None
    anomalies: list[dict[str, Any]] = []

    if len(monthly_df) >= 2:
        monthly_df["mom_growth_pct"] = monthly_df["total_revenue"].pct_change() * 100.0
        latest = monthly_df.iloc[-1]
        prev = monthly_df.iloc[-2]
        latest_month = str(latest["sales_month"])
        if prev["total_revenue"]:
            mom_rev_pct = ((latest["total_revenue"] - prev["total_revenue"]) / prev["total_revenue"]) * 100.0
        if prev["order_count"]:
            mom_ord_pct = ((latest["order_count"] - prev["order_count"]) / prev["order_count"]) * 100.0

        mean_rev = float(monthly_df["total_revenue"].mean())
        std_rev = float(monthly_df["total_revenue"].std(ddof=0))
        if std_rev > 0:
            for _, row in monthly_df.iterrows():
                z = (float(row["total_revenue"]) - mean_rev) / std_rev
                if abs(z) >= 1.5:
                    anomalies.append(
                        {
                            "month": str(row["sales_month"]),
                            "revenue": float(row["total_revenue"]),
                            "orders": int(row["order_count"]),
                            "z_score": round(z, 2),
                            "direction": "Spike" if z > 0 else "Dip",
                        }
                    )

    return {
        "success": True,
        "kpis": {
            "total_revenue": float(kpi_row.get("total_revenue", 0.0)),
            "total_orders": int(kpi_row.get("total_orders", 0)),
            "total_customers": total_customers,
            "active_customers": int(kpi_row.get("active_customers", 0)),
            "avg_order_value": float(kpi_row.get("avg_order_value", 0.0)),
            "latest_month": latest_month,
            "mom_rev_pct": mom_rev_pct,
            "mom_ord_pct": mom_ord_pct,
        },
        "monthly_df": monthly_df,
        "top_products_df": top_products_df,
        "category_df": category_df,
        "city_df": city_df,
        "anomalies": anomalies,
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_dashboard_data_cached(use_sample_db: bool) -> dict[str, Any]:
    """Cache dashboard SQL results for 60s so theme/page switches are instantaneous."""
    db = get_active_db(use_sample_db)
    return load_dashboard_data(db)


def _apply_plotly_theme(fig: go.Figure, theme: str, title: str, height: int = 360) -> go.Figure:
    """Apply consistent, fixed-height SaaS dark/light styling to dashboard Plotly charts."""
    is_dark = theme == "Dark"
    font_color = "#E2E8F0" if is_dark else "#1E293B"
    grid_color = "rgba(148, 163, 184, 0.15)" if is_dark else "rgba(15, 23, 42, 0.08)"

    fig.update_layout(
        height=height,
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, font=dict(size=15, color=font_color), x=0.01),
        font=dict(color=font_color, family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
        margin=dict(l=16, r=16, t=46, b=24),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=grid_color),
        hoverlabel=dict(bgcolor="#1E293B" if is_dark else "#FFFFFF", font_size=13),
    )
    return fig


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------

def render_overview_dashboard(
    settings: Settings,
    theme: str,
    use_sample_db: bool,
) -> None:
    render_page_header(
        "Overview Dashboard",
        "Real-time business KPIs, monthly revenue trends, category & city analytics, and Gemini AI executive insights.",
    )

    data = load_dashboard_data_cached(use_sample_db)

    if not data.get("success"):
        st.error(f"Unable to load live MySQL dashboard data: {data.get('error')}")
        st.info(
            "Start your local MySQL server and run `python database/seed_data.py --reset --setup-readonly-user`, "
            "or turn **Use Built-in Sample Dataset** ON in the left sidebar."
        )
        return

    kpis = data["kpis"]
    monthly_df: pd.DataFrame = data["monthly_df"]
    top_products_df: pd.DataFrame = data["top_products_df"]
    category_df: pd.DataFrame = data["category_df"]
    city_df: pd.DataFrame = data["city_df"]
    anomalies: list[dict[str, Any]] = data["anomalies"]

    # --- KPI Row ---
    c1, c2, c3, c4 = st.columns(4)
    mom_rev = kpis["mom_rev_pct"]
    mom_ord = kpis["mom_ord_pct"]
    latest_label = kpis["latest_month"] or "Latest"

    with c1:
        delta_str = (
            f"{format_percent(mom_rev)} MoM ({latest_label})"
            if mom_rev is not None
            else "All-time gross revenue"
        )
        tone = "positive" if (mom_rev or 0) >= 0 else "negative"
        render_kpi_card("Total Revenue", format_currency(kpis["total_revenue"]), delta_str, tone)

    with c2:
        delta_str = (
            f"{format_percent(mom_ord)} MoM orders"
            if mom_ord is not None
            else "Completed transactions"
        )
        tone = "positive" if (mom_ord or 0) >= 0 else "negative"
        render_kpi_card("Total Orders", format_number(kpis["total_orders"]), delta_str, tone)

    with c3:
        active_pct = (
            (kpis["active_customers"] / kpis["total_customers"]) * 100.0
            if kpis["total_customers"]
            else 0.0
        )
        render_kpi_card(
            "Total Customers",
            format_number(kpis["total_customers"]),
            f"{format_number(kpis['active_customers'])} active buyers ({active_pct:.0f}%)",
            "neutral",
        )

    with c4:
        orders_per_cust = (
            kpis["total_orders"] / kpis["active_customers"] if kpis["active_customers"] else 0.0
        )
        render_kpi_card(
            "Average Order Value",
            format_currency(kpis["avg_order_value"]),
            f"{orders_per_cust:.1f} orders / active customer",
            "neutral",
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # --- Charts Row 1: Monthly Revenue Trend + Sales by Category ---
    col_left, col_right = st.columns([3, 2])

    with col_left:
        if not monthly_df.empty:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["sales_month"],
                    y=monthly_df["total_revenue"],
                    mode="lines+markers",
                    name="Revenue ($)",
                    line=dict(color=CHART_COLORS[0], width=3),
                    marker=dict(size=7, color=CHART_COLORS[1]),
                    fill="tozeroy",
                    fillcolor="rgba(99, 102, 241, 0.14)",
                    hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>",
                )
            )
            _apply_plotly_theme(fig_trend, theme, "Monthly Revenue Trend", height=360)
            fig_trend.update_yaxes(tickprefix="$")
            st.plotly_chart(fig_trend, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with col_right:
        if not category_df.empty:
            fig_cat = px.pie(
                category_df,
                names="category",
                values="total_revenue",
                hole=0.52,
                color_discrete_sequence=CHART_COLORS,
            )
            fig_cat.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f}<br>Share: %{percent}<extra></extra>",
            )
            _apply_plotly_theme(fig_cat, theme, "Revenue Share by Category", height=360)
            fig_cat.update_layout(showlegend=False)
            st.plotly_chart(fig_cat, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # --- Charts Row 2: Top 10 Products + Revenue by City ---
    col_prod, col_city = st.columns([1, 1])

    with col_prod:
        if not top_products_df.empty:
            fig_prod = px.bar(
                top_products_df.sort_values("total_revenue", ascending=True),
                x="total_revenue",
                y="product_name",
                orientation="h",
                color="category",
                color_discrete_sequence=CHART_COLORS,
                hover_data={"units_sold": True, "total_revenue": ":,.2f"},
            )
            _apply_plotly_theme(fig_prod, theme, "Top 10 Products by Revenue", height=390)
            fig_prod.update_xaxes(tickprefix="$", title="Total Revenue ($)")
            fig_prod.update_yaxes(title="")
            fig_prod.update_layout(
                legend=dict(orientation="h", y=-0.22, x=0, title=None),
                margin=dict(l=16, r=16, t=46, b=64),
            )
            st.plotly_chart(fig_prod, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with col_city:
        if not city_df.empty:
            fig_city = px.bar(
                city_df,
                x="city",
                y="total_revenue",
                color="total_revenue",
                color_continuous_scale=["#06B6D4", "#6366F1"],
                hover_data={"order_count": True, "customer_count": True, "avg_order_value": ":,.2f"},
            )
            _apply_plotly_theme(fig_city, theme, "Revenue by City", height=390)
            fig_city.update_layout(
                coloraxis_showscale=False,
                margin=dict(l=16, r=16, t=46, b=64),
            )
            fig_city.update_xaxes(title="", tickangle=-30)
            fig_city.update_yaxes(tickprefix="$", title="Total Revenue ($)")
            st.plotly_chart(fig_city, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # --- Data-Driven Highlights & Gemini AI Executive Insights ---
    st.markdown("---")
    ins_col1, ins_col2 = st.columns([1, 1])

    with ins_col1:
        st.subheader("Verified SQL Highlights & Anomalies")
        top_cat = category_df.iloc[0] if not category_df.empty else None
        top_city = city_df.iloc[0] if not city_df.empty else None
        top_prod = top_products_df.iloc[0] if not top_products_df.empty else None

        bullets: list[str] = []
        if top_cat is not None:
            cat_share = (float(top_cat["total_revenue"]) / kpis["total_revenue"]) * 100.0 if kpis["total_revenue"] else 0.0
            bullets.append(
                f"<strong>Leading Category:</strong> <code>{top_cat['category']}</code> generated "
                f"<strong>{format_currency(top_cat['total_revenue'])}</strong> "
                f"({cat_share:.1f}% of total revenue across {format_number(top_cat['order_count'])} orders)."
            )
        if top_city is not None:
            bullets.append(
                f"<strong>Top Market:</strong> <code>{top_city['city']}</code> leads with "
                f"<strong>{format_currency(top_city['total_revenue'])}</strong> "
                f"({format_number(top_city['order_count'])} orders, AOV {format_currency(top_city['avg_order_value'])})."
            )
        if top_prod is not None:
            bullets.append(
                f"<strong>Best-Selling Product:</strong> <code>{top_prod['product_name']}</code> brought in "
                f"<strong>{format_currency(top_prod['total_revenue'])}</strong> "
                f"({format_number(top_prod['units_sold'])} units sold)."
            )
        if anomalies:
            top_anom = max(anomalies, key=lambda a: abs(a["z_score"]))
            bullets.append(
                f"<strong>Unusual Sales Pattern Detected:</strong> <code>{top_anom['month']}</code> showed a significant revenue "
                f"<strong>{top_anom['direction']}</strong> of <strong>{format_currency(top_anom['revenue'])}</strong> "
                f"across {format_number(top_anom['orders'])} orders (z-score: {top_anom['z_score']:+.2f})."
            )

        st.markdown(
            "<div class='insight-card'>" + "<br><br>".join(bullets) + "</div>",
            unsafe_allow_html=True,
        )

    with ins_col2:
        st.subheader("Gemini AI Executive Insights")
        st.caption(
            "Generates an executive narrative using Google Gemini strictly grounded in the verified SQL metrics above."
        )
        if st.button("Generate AI Executive Summary", type="primary", width="stretch"):
            if not settings.has_gemini_key():
                st.warning(
                    "Add your free `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) "
                    "to `.env` and refresh the page to generate live Gemini insights."
                )
            else:
                metrics_snapshot = {
                    "kpis": kpis,
                    "top_5_products": top_products_df.head(5).to_dict(orient="records"),
                    "categories": category_df.to_dict(orient="records"),
                    "top_6_cities": city_df.head(6).to_dict(orient="records"),
                    "recent_6_months": monthly_df.tail(6).to_dict(orient="records"),
                    "detected_anomalies": anomalies,
                }
                with st.spinner("Gemini is analyzing your verified SQL metrics..."):
                    agent = SQLInsightAgent(settings=settings, use_sample_db=use_sample_db)
                    st.session_state["dashboard_ai_insights"] = agent.generate_dashboard_insights(
                        metrics_snapshot
                    )

        ai_box = st.session_state.get("dashboard_ai_insights")
        if ai_box:
            if ai_box.get("success"):
                st.markdown(
                    f"<div class='insight-card'>{ai_box['insights']}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Model: `{ai_box.get('model')}`")
            else:
                st.error(ai_box.get("error", "Could not generate AI insights."))
        else:
            st.info(
                "Click **Generate AI Executive Summary** to have Google Gemini summarize trends, "
                "month-over-month momentum, and anomalies from your real SQL results."
            )


# ---------------------------------------------------------------------------
# Page 2: AI SQL Assistant (Chat Interface)
# ---------------------------------------------------------------------------

def _render_assistant_payload(entry: dict[str, Any], theme: str, key_prefix: str) -> None:
    """Render an assistant message's text, SQL viewer, DataFrame table, chart, and MCP audit log."""
    st.markdown(entry.get("content", ""))

    if entry.get("error"):
        st.warning(entry["error"])

    sql_query = entry.get("sql_query")
    if sql_query:
        with st.expander("View Generated SQL Query", expanded=True):
            st.code(sql_query, language="sql")
            meta_parts: list[str] = []
            if entry.get("row_count") is not None:
                meta_parts.append(f"Rows returned: **{entry['row_count']}**")
            if entry.get("execution_time_ms") is not None:
                meta_parts.append(f"Execution time: **{entry['execution_time_ms']} ms**")
            if entry.get("truncated"):
                meta_parts.append("*(Results capped at MAX_QUERY_ROWS)*")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

    rows = entry.get("rows") or []
    columns = entry.get("columns") or []
    if rows and columns:
        df = pd.DataFrame(rows, columns=columns)

        chart_spec = entry.get("chart_spec")
        if chart_spec:
            fig = build_plotly_chart(df, chart_spec, theme=theme.lower())
            if fig is not None:
                st.plotly_chart(
                    fig,
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                    key=f"chart_{key_prefix}",
                )

        with st.expander(f"View Query Results Table ({len(df)} rows)", expanded=len(df) <= 15):
            st.dataframe(df, width="stretch", hide_index=True)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Results as CSV",
                data=csv_bytes,
                file_name=f"sql_insight_{key_prefix}.csv",
                mime="text/csv",
                key=f"csv_{key_prefix}",
            )

    tool_calls = entry.get("tool_calls") or []
    if tool_calls:
        with st.expander(f"MCP Tool Audit Trail ({len(tool_calls)} calls)", expanded=False):
            for idx, tc in enumerate(tool_calls, start=1):
                status_icon = "✅" if tc.get("success") else "❌"
                st.markdown(
                    f"{idx}. {status_icon} **`{tc.get('tool_name')}`** "
                    f"(Round {tc.get('round')}) — args: `{tc.get('arguments')}`"
                )
                if tc.get("error"):
                    st.caption(f"Error: {tc['error']}")


def render_ai_assistant(settings: Settings, theme: str, use_sample_db: bool) -> None:
    render_page_header(
        "AI SQL Assistant",
        "Ask business questions in plain English. Google Gemini inspects your schema, writes verified read-only SQL, runs it via MCP, and explains the real results.",
    )

    if not settings.has_gemini_key():
        st.warning(
            "**Google Gemini API key not configured yet.** Copy `.env.example` to `.env`, get a free key from "
            "[aistudio.google.com/apikey](https://aistudio.google.com/apikey), paste it as `GEMINI_API_KEY=...`, and refresh."
        )

    with st.expander(
        "Example Business Questions (Click to Ask)",
        expanded=len(st.session_state["chat_messages"]) == 0,
    ):
        q_cols = st.columns(2)
        for idx, example_q in enumerate(EXAMPLE_QUESTIONS):
            with q_cols[idx % 2]:
                if st.button(example_q, key=f"example_q_{idx}", width="stretch"):
                    st.session_state["pending_question"] = example_q
                    st.rerun()

    if st.session_state["chat_messages"]:
        if st.button("Clear Conversation", type="secondary"):
            st.session_state["chat_messages"] = []
            st.rerun()

    for idx, msg in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_payload(msg, theme=theme, key_prefix=f"msg_{idx}")

    typed_prompt = st.chat_input(
        "Ask a business question (e.g., 'What are the top 5 cities by revenue in 2026?')"
    )
    active_question = typed_prompt or st.session_state.pop("pending_question", None)

    if active_question:
        st.session_state["chat_messages"].append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        prior_turns = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"][:-1]
            if m.get("role") in ("user", "assistant")
        ]

        with st.chat_message("assistant"):
            with st.spinner("Gemini is inspecting schema, writing SQL, and querying via MCP..."):
                agent = SQLInsightAgent(settings=settings, use_sample_db=use_sample_db)
                result: AgentResponse = agent.ask_sync(
                    active_question,
                    conversation_history=prior_turns,
                )

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": result.answer,
                "success": result.success,
                "sql_query": result.sql_query,
                "columns": result.columns,
                "rows": result.rows,
                "row_count": result.row_count,
                "truncated": result.truncated,
                "execution_time_ms": result.execution_time_ms,
                "chart_spec": result.chart_spec,
                "tool_calls": result.tool_calls,
                "error": result.error if not result.success else None,
                "timestamp": result.timestamp,
            }
            st.session_state["chat_messages"].append(assistant_entry)

            st.session_state["query_history"].insert(
                0,
                {
                    "timestamp": result.timestamp,
                    "source": "AI Assistant",
                    "question": active_question,
                    "sql_query": result.sql_query or "(No SQL executed)",
                    "success": result.success,
                    "row_count": result.row_count,
                    "execution_time_ms": result.execution_time_ms,
                    "answer": result.answer,
                    "columns": result.columns,
                    "rows": result.rows,
                    "chart_spec": result.chart_spec,
                    "error": result.error,
                },
            )

            _render_assistant_payload(
                assistant_entry,
                theme=theme,
                key_prefix=f"msg_{len(st.session_state['chat_messages']) - 1}",
            )


# ---------------------------------------------------------------------------
# Page 3: Query History
# ---------------------------------------------------------------------------

def render_query_history(theme: str) -> None:
    render_page_header(
        "Query History",
        "Audit log of every business question and SQL query executed during this session.",
    )

    history: list[dict[str, Any]] = st.session_state.get("query_history", [])
    if not history:
        st.info(
            "No queries recorded yet. Ask a question in **AI SQL Assistant** or run a query in **Database Explorer** to populate your history."
        )
        return

    top_bar1, top_bar2 = st.columns([3, 1])
    with top_bar1:
        search_term = st.text_input(
            "Filter history by keyword (question or SQL)",
            placeholder="e.g., revenue, city, Electronics...",
        )
    with top_bar2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear History", width="stretch"):
            st.session_state["query_history"] = []
            st.rerun()

    filtered = [
        item
        for item in history
        if not search_term
        or search_term.lower() in item.get("question", "").lower()
        or search_term.lower() in item.get("sql_query", "").lower()
    ]

    summary_rows = [
        {
            "Time": h["timestamp"],
            "Source": h.get("source", "AI Assistant"),
            "Status": "✅ Success" if h.get("success") else "❌ Error",
            "Question": h.get("question", ""),
            "Rows": h.get("row_count", 0),
            "Latency (ms)": h.get("execution_time_ms") or "—",
        }
        for h in filtered
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.subheader("Detailed Query Records")
    for idx, item in enumerate(filtered):
        badge = "✅" if item.get("success") else "❌"
        title = f"{badge} [{item['timestamp']}] {item.get('question', 'SQL Query')}"
        with st.expander(title, expanded=(idx == 0)):
            if item.get("answer"):
                st.markdown(item["answer"])
            if item.get("sql_query"):
                st.code(item["sql_query"], language="sql")
            if item.get("rows") and item.get("columns"):
                df = pd.DataFrame(item["rows"], columns=item["columns"])
                if item.get("chart_spec"):
                    fig = build_plotly_chart(df, item["chart_spec"], theme=theme.lower())
                    if fig is not None:
                        st.plotly_chart(
                            fig,
                            width="stretch",
                            theme=None,
                            config=PLOTLY_CONFIG,
                            key=f"hist_chart_{idx}",
                        )
                st.dataframe(df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 4: Database Explorer
# ---------------------------------------------------------------------------

def render_database_explorer(db: DatabaseManager) -> None:
    render_page_header(
        "Database Explorer",
        "Inspect live database tables, columns, primary/foreign keys, sample records, and test read-only SQL queries safely.",
    )

    schema = db.get_database_schema()
    if not schema.get("success"):
        st.error(f"Could not inspect database schema: {schema.get('error')}")
        return

    tables = schema.get("tables", [])
    relationships = schema.get("relationships", [])

    t_cols = st.columns(max(len(tables), 1))
    for col_box, tbl in zip(t_cols, tables):
        with col_box:
            render_kpi_card(
                f"Table: {tbl['table_name']}",
                f"{format_number(tbl['row_count'])} rows",
                f"{len(tbl['columns'])} columns",
                "neutral",
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    if relationships:
        st.subheader("Table Relationships (Foreign Keys)")
        rel_df = pd.DataFrame(
            [
                {
                    "Source Table": r["from_table"],
                    "Foreign Key Column": r["from_column"],
                    "References": f"{r['to_table']}.{r['to_column']}",
                }
                for r in relationships
            ]
        )
        st.dataframe(rel_df, width="stretch", hide_index=True)

    st.subheader("Inspect Table Schema & Sample Rows")
    table_names = [t["table_name"] for t in tables]
    if table_names:
        selected_table = st.selectbox("Select a table", table_names)
        details = db.get_table_details(selected_table, sample_limit=10)
        if details.get("success"):
            c_left, c_right = st.columns([2, 3])
            with c_left:
                st.markdown("**Columns & Types**")
                col_rows = [
                    {
                        "Column": c["name"],
                        "Type": c["type"],
                        "Primary Key": "🔑 PK" if c["primary_key"] else "",
                        "Nullable": "Yes" if c["nullable"] else "No",
                    }
                    for c in details["columns"]
                ]
                st.dataframe(pd.DataFrame(col_rows), width="stretch", hide_index=True)
            with c_right:
                st.markdown(f"**Sample Records (`{selected_table}` — first {len(details['sample_rows'])} rows)**")
                st.dataframe(pd.DataFrame(details["sample_rows"]), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Read-Only SQL Playground (AST-Validated)")
    st.caption(
        "Test custom `SELECT` or `WITH` CTE queries directly. Any modifying query (`DROP`, `DELETE`, `UPDATE`, multi-statement) is automatically blocked by `sqlglot`."
    )
    default_sql = (
        "SELECT p.category, COUNT(o.order_id) AS order_count, "
        "ROUND(SUM(o.quantity * p.price), 2) AS total_revenue\n"
        "FROM orders o\n"
        "JOIN products p ON o.product_id = p.product_id\n"
        "GROUP BY p.category\n"
        "ORDER BY total_revenue DESC"
    )
    user_sql = st.text_area("SQL Query", value=default_sql, height=130)
    if st.button("Run Read-Only Query", type="primary"):
        res = db.execute_read_only_query(user_sql)
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        st.session_state["query_history"].insert(
            0,
            {
                "timestamp": now_str,
                "source": "SQL Playground",
                "question": "Manual SQL Playground Query",
                "sql_query": user_sql,
                "success": bool(res.get("success")),
                "row_count": res.get("row_count", 0),
                "execution_time_ms": res.get("execution_time_ms"),
                "answer": "",
                "columns": res.get("columns") or [],
                "rows": res.get("rows") or [],
                "chart_spec": None,
                "error": res.get("error"),
            },
        )

        if res.get("success"):
            st.success(
                f"Query succeeded: **{res['row_count']} rows** returned in **{res['execution_time_ms']} ms**."
            )
            df = pd.DataFrame(res["rows"], columns=res["columns"])
            st.dataframe(df, width="stretch", hide_index=True)
        elif res.get("blocked"):
            st.error(f"🛡️ Security Validator Blocked Query: {res.get('error')}")
        else:
            st.error(f"Query Error: {res.get('error')}")


# ---------------------------------------------------------------------------
# Page 5: About Project
# ---------------------------------------------------------------------------

def render_about_project(settings: Settings, db: DatabaseManager, use_sample_db: bool) -> None:
    render_page_header(
        "About Project",
        "Architecture, security engineering, technology stack, and live system diagnostics for the Gemini-Connected SQL Insight Agent (MCP).",
    )

    st.markdown(
        """
        ### Project Overview
        **SQL Insight Agent (Gemini + MCP)** is a production-minded analytics application that lets
        business users query a MySQL database in plain English. Instead of giving an LLM direct database
        credentials or shell access, all database operations pass through a dedicated **Model Context Protocol (MCP)**
        server enforcing strict **AST-based SQL validation**, **read-only credentials**, **row caps**, and **query timeouts**.
        """
    )

    st.markdown("### System Architecture")
    st.code(
        """
┌─────────────────────────────────────────────────────────────────────────┐
│                    Streamlit Web UI (app.py)                            │
│   Overview Dashboard │ AI SQL Assistant │ History │ DB Explorer │ About │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             Google Gemini + MCP Client Orchestrator (agent.py)          │
│     Google GenAI SDK (Function Calling) ◄──► MCP ClientSession (stdio)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ JSON-RPC over stdio
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                  Local Python MCP Server (server.py)                    │
│     Tools: get_database_schema() │ get_table_details() │ run_sql_query()│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│        SQL Security Layer (utils/sql_validator.py via sqlglot)          │
│   AST Parse │ Single Statement │ SELECT/CTE Only │ Block Functions/Sys  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│           SQLAlchemy + PyMySQL Read-Only Layer (database.py)            │
│       Dedicated `sql_insight_ro` Account │ Row Caps │ Timeouts          │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    MySQL 8.0 Database (sql_insight_db)                  │
│               customers (150) │ products (36) │ orders (1,500)          │
└─────────────────────────────────────────────────────────────────────────┘
        """,
        language="text",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Security Defense-in-Depth")
        st.markdown(
            """
            - **Layer 1 — Least-Privilege MCP Tools:** Only 3 read-only database tools exposed; zero file, shell, or admin tools.
            - **Layer 2 — AST SQL Validation (`sqlglot`):** Blocks DML/DDL, multi-statement injection, modifying CTEs, executable comments (`/*!`), `FOR UPDATE`, `INTO OUTFILE`, `SLEEP()`, and system schemas.
            - **Layer 3 — Execution Guardrails:** Automatic `LIMIT` clamping, MySQL `MAX_EXECUTION_TIME` timeout, and `SET TRANSACTION READ ONLY`.
            - **Layer 4 — Database Engine & Secret Safety:** Dedicated `SELECT`-only MySQL account (`sql_insight_ro`), credentials strictly in `.env`, masked in all logs and errors.
            """
        )

    with col_b:
        st.markdown("### Technology Stack")
        pills = [
            "Python 3.10 / 3.12",
            "Google Gemini API (Free Tier)",
            "Model Context Protocol (MCP)",
            "MySQL 8.0",
            "SQLAlchemy 2.x",
            "PyMySQL",
            "sqlglot AST Parser",
            "Pandas",
            "Plotly",
            "Streamlit",
            "Pytest",
        ]
        st.markdown(
            "".join(f"<span class='pill-badge'>{p}</span>" for p in pills),
            unsafe_allow_html=True,
        )

        st.markdown("### Live Environment Diagnostics (Secrets Masked)")
        status = db.test_connection()
        diag = {
            **settings.safe_summary(),
            "active_data_mode": "In-Memory Sample Preview (1,500 orders)" if use_sample_db else "Live MySQL",
            "db_connected": status.get("connected", False),
            "db_dialect": status.get("dialect", "unknown"),
        }
        st.json(diag)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    settings = get_settings(reload_env=True)
    init_session_state(settings)

    with st.sidebar:
        st.markdown("## 📊 SQL Insight Agent")
        st.caption("Gemini AI + MCP Analytics Suite")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "Overview Dashboard",
                "AI SQL Assistant",
                "Query History",
                "Database Explorer",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**Theme**")
        theme = st.radio(
            "Theme Selector",
            options=["Dark", "Light"],
            index=0 if st.session_state["theme"] == "Dark" else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state["theme"] = theme

        st.markdown("**Data Source**")
        use_sample_db = st.toggle(
            "Use Built-in Sample Dataset",
            value=st.session_state["use_sample_db"],
            help=(
                "OFF = Live MySQL `sql_insight_db`. "
                "ON = Built-in 1,500-order sample dataset for instant analytics."
            ),
        )
        st.session_state["use_sample_db"] = use_sample_db

        db = get_active_db(use_sample_db)
        db_connected = True if use_sample_db else (
            _is_mysql_port_open(settings.db_host, settings.db_port)
            and bool(db.test_connection().get("connected"))
        )

        st.markdown("---")
        st.markdown("**System Status**")
        if db_connected:
            mode_label = "Sample DB (1,500 orders)" if use_sample_db else f"MySQL (`{settings.db_name}`)"
            st.markdown(f"<span class='status-ok'>● Database:</span> {mode_label}", unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-warn'>● Database:</span> MySQL Offline", unsafe_allow_html=True)

        if settings.has_gemini_key():
            st.markdown(
                f"<span class='status-ok'>● Gemini AI:</span> Ready (`{settings.gemini_model}`)",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<span class='status-warn'>● Gemini AI:</span> `GEMINI_API_KEY` Missing",
                unsafe_allow_html=True,
            )

    inject_theme_css(theme)

    if page == "Overview Dashboard":
        render_overview_dashboard(settings, theme, use_sample_db)
    elif page == "AI SQL Assistant":
        render_ai_assistant(settings, theme, use_sample_db)
    elif page == "Query History":
        render_query_history(theme)
    elif page == "Database Explorer":
        render_database_explorer(db)
    elif page == "About Project":
        render_about_project(settings, db, use_sample_db)


if __name__ == "__main__":
    main()
