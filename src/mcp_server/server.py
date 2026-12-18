"""Official Model Context Protocol (MCP) Server for MarketMind AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from src.mcp_server.tools import (
    tool_compare_merchants,
    tool_execute_approved_analytics_query,
    tool_get_customer_insights,
    tool_get_forecast_summary,
    tool_get_merchant_anomalies,
    tool_get_merchant_risk_score,
    tool_get_merchant_summary,
    tool_get_monthly_merchant_performance,
    tool_get_operational_kpis,
    tool_search_business_knowledge,
)


mcp = MCPServer(
    name="MarketMind AI Analytics MCP",
    instructions=(
        "Read-only business intelligence, merchant risk, anomaly, forecasting, "
        "RAG, and SQLGlot-validated analytics tools for MarketMind AI."
    ),
    version="1.0.0",
)


@mcp.tool()
def get_merchant_summary(
    top_n: int = 10,
    sort_by: str = "total_product_revenue",
    state_filter: Optional[str] = None,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get top merchant scorecards and aggregate revenue/order metrics."""
    return tool_get_merchant_summary(
        top_n=top_n,
        sort_by=sort_by,
        state_filter=state_filter,
        role=role,
        actor=actor,
    )


@mcp.tool()
def get_merchant_risk_score(
    seller_id: Optional[str] = None,
    risk_tier: Optional[str] = None,
    top_n: int = 10,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get explainable merchant operational risk scores and driver breakdowns."""
    return tool_get_merchant_risk_score(
        seller_id=seller_id,
        risk_tier=risk_tier,
        top_n=top_n,
        role=role,
        actor=actor,
    )


@mcp.tool()
def get_merchant_anomalies(
    seller_id: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    top_n: int = 15,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get statistical merchant anomalies and investigation workflow statuses."""
    return tool_get_merchant_anomalies(
        seller_id=seller_id,
        severity=severity,
        status=status,
        top_n=top_n,
        role=role,
        actor=actor,
    )


@mcp.tool()
def compare_merchants(
    seller_ids: List[str],
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Compare 1 to 5 merchants side-by-side across operational and risk metrics."""
    return tool_compare_merchants(seller_ids=seller_ids, role=role, actor=actor)


@mcp.tool()
def get_monthly_merchant_performance(
    seller_id: Optional[str] = None,
    top_n_months: int = 12,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get monthly merchant or platform-wide merchant performance trends."""
    return tool_get_monthly_merchant_performance(
        seller_id=seller_id,
        top_n_months=top_n_months,
        role=role,
        actor=actor,
    )


@mcp.tool()
def get_operational_kpis(
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get platform-wide merchant, delivery, review, risk, and anomaly KPIs."""
    return tool_get_operational_kpis(role=role, actor=actor)


@mcp.tool()
def get_customer_insights(
    top_n: int = 10,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Get privacy-safe aggregated customer segmentation and customer-merchant insights."""
    return tool_get_customer_insights(top_n=top_n, role=role, actor=actor)


@mcp.tool()
def get_forecast_summary(
    horizon: int = 3,
    selection_metric: str = "MAE",
    override_model: Optional[str] = None,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Generate automated CV-selected or manually overridden revenue forecasts."""
    return tool_get_forecast_summary(
        horizon=horizon,
        selection_metric=selection_metric,
        override_model=override_model,
        role=role,
        actor=actor,
    )


@mcp.tool()
def search_business_knowledge(
    query: str,
    top_k: int = 4,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Search MarketMind AI project, dbt, risk, and methodology documentation."""
    return tool_search_business_knowledge(
        query=query, top_k=top_k, role=role, actor=actor
    )


@mcp.tool()
def execute_approved_analytics_query(
    sql: str,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Execute a SQLGlot-validated SELECT query against approved analytics tables."""
    return tool_execute_approved_analytics_query(sql=sql, role=role, actor=actor)


if __name__ == "__main__":
    mcp.run(transport="stdio")
