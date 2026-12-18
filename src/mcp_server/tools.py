"""Typed, RBAC-enforced, read-only BI tool implementations for MarketMind MCP."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.security.audit import SecurityAuditLogger
from src.security.pii import sanitize_error_message
from src.security.rbac import Permission, require_permission


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "analysis"

MAX_RETURNED_RECORDS = 25


@lru_cache(maxsize=1)
def _load_cached_merchant_state() -> Dict[str, Any]:
    """Load or compute merchant scorecard, risk scores, anomalies, and recommendations."""
    import pandas as pd
    from src.merchant_analytics import (
        build_merchant_analytics,
        detect_merchant_anomalies,
        score_merchants,
    )
    from src.recommendations import generate_merchant_recommendations

    scorecard_path = REPORTS_DIR / "merchant_scorecard.csv"
    monthly_path = REPORTS_DIR / "merchant_monthly_trends.csv"
    cat_path = REPORTS_DIR / "merchant_category_performance.csv"
    cust_merch_path = REPORTS_DIR / "customer_merchant_summary.csv"
    risk_path = REPORTS_DIR / "merchant_risk_scores.csv"
    anom_path = REPORTS_DIR / "merchant_anomalies.csv"

    if (
        scorecard_path.exists()
        and monthly_path.exists()
        and risk_path.exists()
        and anom_path.exists()
    ):
        scorecard = pd.read_csv(scorecard_path)
        monthly = pd.read_csv(monthly_path)
        scored = pd.read_csv(risk_path)
        anomalies = pd.read_csv(anom_path)
        cat_df = pd.read_csv(cat_path) if cat_path.exists() else pd.DataFrame()
        cm_df = pd.read_csv(cust_merch_path) if cust_merch_path.exists() else pd.DataFrame()
        risk_summary = {
            "total_merchants": int(len(scored)),
            "tier_distribution": scored["risk_tier"].value_counts().to_dict(),
        }
    else:
        bundle = build_merchant_analytics(save_outputs=True)
        scorecard = bundle.scorecard
        monthly = bundle.monthly_trends
        cat_df = bundle.category_performance
        cm_df = bundle.customer_merchant_summary
        scored, risk_summary = score_merchants(scorecard)
        anomalies = detect_merchant_anomalies(monthly, scorecard_df=scorecard)
        scored.to_csv(risk_path, index=False)
        anomalies.to_csv(anom_path, index=False)
        recs = generate_merchant_recommendations(scored, anomalies_df=anomalies)
        recs.to_csv(REPORTS_DIR / "merchant_recommendations.csv", index=False)

    return {
        "scorecard": scorecard,
        "monthly": monthly,
        "category": cat_df,
        "customer_merchant": cm_df,
        "scored": scored,
        "anomalies": anomalies,
        "risk_summary": risk_summary,
    }


def reset_mcp_cache() -> None:
    """Clear cached merchant analytics state (useful in tests or after pipeline runs)."""
    _load_cached_merchant_state.cache_clear()


class MerchantSummaryInput(BaseModel):
    top_n: int = Field(default=10, ge=1, le=MAX_RETURNED_RECORDS)
    sort_by: str = Field(default="total_product_revenue")
    state_filter: Optional[str] = Field(default=None, max_length=8)
    role: str = Field(default="Analyst")
    actor: str = Field(default="mcp_client")


def tool_get_merchant_summary(
    top_n: int = 10,
    sort_by: str = "total_product_revenue",
    state_filter: Optional[str] = None,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return top merchants and platform merchant KPIs."""
    params = MerchantSummaryInput(
        top_n=top_n, sort_by=sort_by, state_filter=state_filter, role=role, actor=actor
    )
    require_permission(params.role, Permission.VIEW_MERCHANT_ANALYTICS)
    audit = SecurityAuditLogger()

    try:
        from src.merchant_analytics import AnomalyWorkflowStore

        state = _load_cached_merchant_state()
        df = state["scorecard"].copy()
        if params.state_filter:
            df = df[df["seller_state"].str.upper() == params.state_filter.strip().upper()]

        allowed_sorts = {
            "total_product_revenue",
            "total_orders",
            "avg_review_score",
            "cancellation_rate_pct",
            "delivery_delay_rate_pct",
        }
        sort_col = params.sort_by if params.sort_by in allowed_sorts else "total_product_revenue"
        top_df = df.sort_values(sort_col, ascending=False).head(params.top_n)
        cols = [
            "seller_id",
            "seller_city",
            "seller_state",
            "total_orders",
            "total_product_revenue",
            "total_freight_value",
            "avg_order_value",
            "cancellation_rate_pct",
            "delivery_delay_rate_pct",
            "avg_review_score",
            "primary_category",
        ]
        cols = [c for c in cols if c in top_df.columns]
        result = {
            "total_merchants_matched": int(len(df)),
            "aggregate_product_revenue": round(float(df["total_product_revenue"].sum()), 2),
            "aggregate_orders": int(df["total_orders"].sum()),
            "merchants": top_df[cols].fillna("").to_dict(orient="records"),
        }
        audit.log_event("MCP_TOOL_CALL", params.actor, params.role, "get_merchant_summary", "SUCCESS")
        return result
    except Exception as exc:
        audit.log_event("MCP_TOOL_CALL", params.actor, params.role, "get_merchant_summary", "ERROR")
        return {"error": sanitize_error_message(exc, "get_merchant_summary")}


def tool_get_merchant_risk_score(
    seller_id: Optional[str] = None,
    risk_tier: Optional[str] = None,
    top_n: int = 10,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return explainable operational risk scores (not confirmed fraud labels)."""
    require_permission(role, Permission.VIEW_RISK_SCORING)
    top_n = max(1, min(int(top_n), MAX_RETURNED_RECORDS))
    audit = SecurityAuditLogger()

    try:
        from src.merchant_analytics import AnomalyWorkflowStore

        state = _load_cached_merchant_state()
        df = state["scored"].copy()
        if seller_id:
            df = df[df["seller_id"].astype(str).str.startswith(seller_id.strip())]
        if risk_tier:
            df = df[df["risk_tier"].str.lower() == risk_tier.strip().lower()]

        cols = [
            "seller_id",
            "seller_state",
            "total_orders",
            "total_product_revenue",
            "operational_risk_score",
            "risk_tier",
            "primary_risk_driver",
            "risk_explanation",
            "cancellation_rate_pct",
            "delivery_delay_rate_pct",
            "avg_review_score",
        ]
        cols = [c for c in cols if c in df.columns]
        out_df = df.head(top_n)[cols].fillna("")
        audit.log_event("MCP_TOOL_CALL", actor, role, "get_merchant_risk_score", "SUCCESS")
        return {
            "disclaimer": "Operational risk indicators only; Olist has no verified fraud/AML labels.",
            "tier_distribution": state["scored"]["risk_tier"].value_counts().to_dict(),
            "matched_count": int(len(df)),
            "records": out_df.to_dict(orient="records"),
        }
    except Exception as exc:
        return {"error": sanitize_error_message(exc, "get_merchant_risk_score")}


def tool_get_merchant_anomalies(
    seller_id: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    top_n: int = 15,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return statistical operational anomalies with current workflow status."""
    require_permission(role, Permission.VIEW_ANOMALIES)
    top_n = max(1, min(int(top_n), MAX_RETURNED_RECORDS))
    audit = SecurityAuditLogger()

    try:
        from src.merchant_analytics import AnomalyWorkflowStore

        state = _load_cached_merchant_state()
        df = AnomalyWorkflowStore().apply_statuses(state["anomalies"].copy())
        if seller_id:
            df = df[df["seller_id"].astype(str).str.startswith(seller_id.strip())]
        if severity:
            df = df[df["severity"].str.lower() == severity.strip().lower()]
        if status:
            df = df[df["investigation_status"].str.lower() == status.strip().lower()]

        audit.log_event("MCP_TOOL_CALL", actor, role, "get_merchant_anomalies", "SUCCESS")
        return {
            "disclaimer": "Statistical operational anomalies; never treated as confirmed fraud.",
            "total_matched": int(len(df)),
            "severity_breakdown": df["severity"].value_counts().to_dict() if not df.empty else {},
            "anomalies": df.head(top_n).fillna("").to_dict(orient="records"),
        }
    except Exception as exc:
        return {"error": sanitize_error_message(exc, "get_merchant_anomalies")}


def tool_compare_merchants(
    seller_ids: List[str],
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Compare 2 to 5 merchants side-by-side on KPIs and risk scores."""
    require_permission(role, Permission.VIEW_MERCHANT_ANALYTICS)
    if not seller_ids or len(seller_ids) > 5:
        raise ValueError("Provide between 1 and 5 seller_ids to compare.")
    state = _load_cached_merchant_state()
    df = state["scored"]
    matched = df[df["seller_id"].isin([s.strip() for s in seller_ids])]
    cols = [
        "seller_id",
        "seller_state",
        "total_orders",
        "total_product_revenue",
        "avg_order_value",
        "cancellation_rate_pct",
        "delivery_delay_rate_pct",
        "avg_review_score",
        "operational_risk_score",
        "risk_tier",
    ]
    cols = [c for c in cols if c in matched.columns]
    SecurityAuditLogger().log_event("MCP_TOOL_CALL", actor, role, "compare_merchants", "SUCCESS")
    return {"comparison": matched[cols].fillna("").to_dict(orient="records")}


def tool_get_monthly_merchant_performance(
    seller_id: Optional[str] = None,
    top_n_months: int = 12,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return monthly merchant or platform-wide merchant trend rows."""
    require_permission(role, Permission.VIEW_MERCHANT_ANALYTICS)
    top_n_months = max(1, min(int(top_n_months), 24))
    state = _load_cached_merchant_state()
    df = state["monthly"].copy()
    if seller_id:
        df = df[df["seller_id"].astype(str).str.startswith(seller_id.strip())]
        out = df.sort_values("order_month", ascending=False).head(top_n_months)
    else:
        out = (
            df.groupby("order_month", as_index=False)
            .agg(
                active_merchants=("seller_id", "nunique"),
                monthly_orders=("monthly_orders", "sum"),
                monthly_product_revenue=("monthly_product_revenue", "sum"),
                avg_cancellation_rate=("monthly_cancellation_rate", "mean"),
                avg_delay_rate=("monthly_delay_rate", "mean"),
            )
            .sort_values("order_month", ascending=False)
            .head(top_n_months)
        )
    SecurityAuditLogger().log_event(
        "MCP_TOOL_CALL", actor, role, "get_monthly_merchant_performance", "SUCCESS"
    )
    return {"monthly_records": out.fillna("").to_dict(orient="records")}


def tool_get_operational_kpis(
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return platform-wide operational, merchant, delivery, and risk KPIs."""
    require_permission(role, Permission.VIEW_DASHBOARDS)
    state = _load_cached_merchant_state()
    sc = state["scorecard"]
    scored = state["scored"]
    anomalies = state["anomalies"]

    total_orders = int(sc["total_orders"].sum())
    total_delivered = int(sc["delivered_orders"].sum())
    total_cancelled = int(sc["cancelled_orders"].sum())
    total_late = int(sc["late_delivered_orders"].sum())

    SecurityAuditLogger().log_event("MCP_TOOL_CALL", actor, role, "get_operational_kpis", "SUCCESS")
    return {
        "total_merchants": int(len(sc)),
        "total_merchant_order_links": total_orders,
        "total_product_revenue_r": round(float(sc["total_product_revenue"].sum()), 2),
        "total_freight_value_r": round(float(sc["total_freight_value"].sum()), 2),
        "overall_cancellation_rate_pct": round(
            total_cancelled / max(total_orders, 1) * 100.0, 2
        ),
        "overall_delivery_delay_rate_pct": round(
            total_late / max(total_delivered, 1) * 100.0, 2
        ),
        "weighted_avg_review_score": round(float(sc["avg_review_score"].mean()), 2),
        "high_or_critical_risk_merchants": int(
            scored["risk_tier"].isin(["High", "Critical"]).sum()
        ),
        "total_anomalies_detected": int(len(anomalies)),
    }


def tool_get_customer_insights(
    top_n: int = 10,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Return aggregated privacy-safe customer segmentation and customer-merchant stats."""
    import pandas as pd

    require_permission(role, Permission.VIEW_DASHBOARDS)
    top_n = max(1, min(int(top_n), MAX_RETURNED_RECORDS))
    state = _load_cached_merchant_state()
    seg_path = REPORTS_DIR / "customer_segment_summary.csv"
    seg_records = (
        pd.read_csv(seg_path).head(top_n).fillna("").to_dict(orient="records")
        if seg_path.exists()
        else []
    )
    cm_records = state["customer_merchant"].head(top_n).fillna("").to_dict(orient="records")
    SecurityAuditLogger().log_event("MCP_TOOL_CALL", actor, role, "get_customer_insights", "SUCCESS")
    return {
        "rfm_segment_summary": seg_records,
        "customer_merchant_by_state": cm_records,
    }


def tool_get_forecast_summary(
    horizon: int = 3,
    selection_metric: str = "MAE",
    override_model: Optional[str] = None,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Run automated CV-selected or manually overridden monthly sales forecasting."""
    import pandas as pd
    from src.forecasting import (
        SUPPORTED_METRICS,
        generate_future_forecast,
        load_and_validate_sales_data,
    )

    require_permission(role, Permission.VIEW_DASHBOARDS)
    if selection_metric not in SUPPORTED_METRICS:
        selection_metric = "MAE"
    horizon = max(1, min(int(horizon), 12))

    sales_df, _ = load_and_validate_sales_data(PROCESSED_DIR / "monthly_sales.csv")
    cv_path = PROCESSED_DIR / "forecast_cross_validation.csv"
    res = generate_future_forecast(
        sales_df=sales_df,
        horizon=horizon,
        selection_metric=selection_metric,
        override_model=override_model,
        cv_csv_path=str(cv_path) if cv_path.exists() else None,
    )
    SecurityAuditLogger().log_event("MCP_TOOL_CALL", actor, role, "get_forecast_summary", "SUCCESS")
    out_df = res.forecast_df.copy()
    out_df["month"] = pd.to_datetime(out_df["month"]).dt.strftime("%Y-%m")
    out_df["forecast_revenue"] = out_df["forecast_revenue"].round(2)
    return {
        "recommended_model": res.recommended_model,
        "active_model": res.active_model,
        "selection_mode": res.selection_mode,
        "selection_metric": res.selection_metric,
        "cv_mae": round(res.active_model_cv_mae, 2),
        "cv_rmse": round(res.active_model_cv_rmse, 2),
        "limitations_note": res.limitations_note,
        "forecasts": out_df.to_dict(orient="records"),
    }


def tool_search_business_knowledge(
    query: str,
    top_k: int = 4,
    role: str = "Viewer",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Search the RAG knowledge base with role-based chunk access control."""
    from src.rag import KnowledgeBaseRAG

    require_permission(role, Permission.USE_RAG)
    top_k = max(1, min(int(top_k), 8))
    rag = KnowledgeBaseRAG()
    rag.build_index_from_documents(persist=False)

    allowed_levels = ("public",)
    if role in ("Analyst", "Admin"):
        allowed_levels = ("public", "analyst")
    if role == "Admin":
        allowed_levels = ("public", "analyst", "admin")

    context, citations, flagged = rag.build_grounded_context(
        query=query, top_k=top_k, allowed_access_levels=allowed_levels
    )
    SecurityAuditLogger().log_event(
        "MCP_TOOL_CALL", actor, role, "search_business_knowledge", "SUCCESS",
        {"citations": len(citations), "injection_flags": flagged},
    )
    return {
        "citations": citations,
        "flagged_injections": flagged,
        "context": context,
    }


def tool_execute_approved_analytics_query(
    sql: str,
    role: str = "Analyst",
    actor: str = "mcp_client",
) -> Dict[str, Any]:
    """Validate SQL via SQLGlot AST and run strictly read-only against approved tables."""
    from src.text_to_sql import SecureTextToSQLEngine

    require_permission(role, Permission.RUN_TEXT_TO_SQL)
    engine = SecureTextToSQLEngine()
    res = engine.execute_validated_sql(sql=sql, actor=actor, role=role)
    return {
        "backend": res.backend,
        "validated_sql": res.sql,
        "row_count": res.row_count,
        "explanation": res.explanation,
        "rows": res.dataframe.head(25).fillna("").to_dict(orient="records"),
    }
