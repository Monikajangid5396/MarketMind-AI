"""Evidence-based Merchant Business Recommendation Engine."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def generate_merchant_recommendations(
    scored_merchants_df: pd.DataFrame,
    anomalies_df: Optional[pd.DataFrame] = None,
    min_orders: int = 10,
    max_recommendations: int = 100,
) -> pd.DataFrame:
    """Generate evidence-backed operational recommendations from actual metrics.

    Every recommendation includes the exact supporting metric, measured baseline,
    business impact, suggested action, priority, and a clearly separated
    expected outcome caveat (never fabricating guaranteed ROI).
    """
    if scored_merchants_df is None or scored_merchants_df.empty:
        return pd.DataFrame(
            columns=[
                "seller_id",
                "seller_state",
                "issue_category",
                "identified_issue",
                "supporting_metric",
                "measured_value",
                "benchmark_threshold",
                "business_impact",
                "suggested_action",
                "priority",
                "expected_outcome",
            ]
        )

    eligible = scored_merchants_df[
        scored_merchants_df["total_orders"] >= min_orders
    ].copy()

    anomaly_counts: Dict[str, int] = {}
    if anomalies_df is not None and not anomalies_df.empty:
        anomaly_counts = (
            anomalies_df.groupby("seller_id")["anomaly_id"].count().to_dict()
        )

    recs: List[Dict[str, object]] = []

    for _, row in eligible.iterrows():
        sid = str(row["seller_id"])
        state = str(row.get("seller_state", "N/A"))
        orders = int(row["total_orders"])
        rev = float(row["total_product_revenue"])
        cancel_rate = float(row.get("cancellation_rate", 0.0))
        delay_rate = float(row.get("delivery_delay_rate", 0.0))
        avg_review = float(row.get("avg_review_score", 5.0)) if pd.notna(row.get("avg_review_score")) else 5.0
        low_rev_rate = float(row.get("low_review_rate", 0.0))
        cat_count = int(row.get("category_count", 1) or 1)
        cat_hhi = float(row.get("category_hhi", 1.0) or 1.0)
        top_cust_share = float(row.get("top_customer_revenue_share", 0.0) or 0.0)
        rev_cv = float(row.get("revenue_cv", 0.0) or 0.0)

        # 1. Delivery performance
        if delay_rate >= 0.15:
            late_orders = int(row.get("late_delivered_orders", 0))
            avg_delay = float(row.get("avg_late_delay_days", 0.0) or 0.0)
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Delivery Performance",
                    "identified_issue": "Elevated late delivery rate across fulfilled orders",
                    "supporting_metric": (
                        f"Delivery delay rate {delay_rate * 100:.1f}% "
                        f"({late_orders} late orders; avg {avg_delay:.1f} days late)"
                    ),
                    "measured_value": round(delay_rate * 100.0, 2),
                    "benchmark_threshold": "15.0% late rate",
                    "business_impact": (
                        f"Impacts fulfillment SLA across {orders} orders (R${rev:,.2f} product revenue)."
                    ),
                    "suggested_action": (
                        "Audit carrier dispatch lead times, buffer estimated delivery dates "
                        "for cross-state routes, and prioritize regional fulfillment partners."
                    ),
                    "priority": "Critical" if delay_rate >= 0.30 else "High",
                    "expected_outcome": (
                        f"Estimated potential benefit: reducing late deliveries toward the "
                        f"<10% platform norm would improve SLA compliance on ~{max(1, int(late_orders * 0.5))} orders."
                    ),
                }
            )

        # 2. Cancellation rate
        if cancel_rate >= 0.05:
            cancelled = int(row.get("cancelled_orders", 0))
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Order Cancellations",
                    "identified_issue": "Above-threshold order cancellation/unavailability rate",
                    "supporting_metric": (
                        f"Cancellation rate {cancel_rate * 100:.1f}% ({cancelled} of {orders} orders)"
                    ),
                    "measured_value": round(cancel_rate * 100.0, 2),
                    "benchmark_threshold": "5.0% cancellation rate",
                    "business_impact": "Direct revenue leakage and buyer trust erosion.",
                    "suggested_action": (
                        "Enforce real-time SKU stock synchronization and review listings "
                        "with repeated unavailable/canceled status."
                    ),
                    "priority": "Critical" if cancel_rate >= 0.12 else "High",
                    "expected_outcome": (
                        f"Measured baseline: {cancelled} cancelled orders. Halving cancellations "
                        f"could recover ~{max(1, cancelled // 2)} orders based on historical AOV "
                        f"(R${float(row.get('avg_order_value', 0.0)):,.2f})."
                    ),
                }
            )

        # 3. Customer experience / reviews
        if avg_review < 3.6 or low_rev_rate >= 0.25:
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Customer Experience",
                    "identified_issue": "Low average customer review score and elevated 1-2 star share",
                    "supporting_metric": (
                        f"Avg review {avg_review:.2f}/5.0; {low_rev_rate * 100:.1f}% low reviews (<=2 stars)"
                    ),
                    "measured_value": round(avg_review, 2),
                    "benchmark_threshold": ">= 3.60 avg review / < 25% low reviews",
                    "business_impact": "Suppresses repeat purchase conversion and marketplace ranking.",
                    "suggested_action": (
                        "Inspect 1-2 star order review comments for packaging damage or "
                        "description mismatches and tighten pre-shipment QA."
                    ),
                    "priority": "High" if avg_review < 3.2 else "Medium",
                    "expected_outcome": (
                        "Estimated potential benefit: addressing top defect drivers typically "
                        "lifts repeat buyer satisfaction; requires post-intervention tracking."
                    ),
                }
            )

        # 4. Category diversification
        if cat_count == 1 and rev >= 15000.0:
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Category Concentration",
                    "identified_issue": "100% revenue concentrated in a single product category",
                    "supporting_metric": (
                        f"1 category ({row.get('primary_category', 'unknown')}), HHI = {cat_hhi:.2f}, "
                        f"revenue R${rev:,.2f}"
                    ),
                    "measured_value": round(cat_hhi, 2),
                    "benchmark_threshold": "HHI < 0.85 or >=2 active categories",
                    "business_impact": "High exposure to single-category demand shifts.",
                    "suggested_action": (
                        "Test adjacent SKU categories complementary to the merchant's primary catalog."
                    ),
                    "priority": "Medium",
                    "expected_outcome": (
                        "Measured concentration: 100% single-category dependency. "
                        "Category expansion benefits cannot be quantified from current Olist history alone."
                    ),
                }
            )

        # 5. Customer concentration
        if top_cust_share >= 0.35:
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Customer Concentration",
                    "identified_issue": "High revenue dependency on a single buyer",
                    "supporting_metric": (
                        f"Top customer accounts for {top_cust_share * 100:.1f}% of merchant revenue"
                    ),
                    "measured_value": round(top_cust_share * 100.0, 2),
                    "benchmark_threshold": "< 35.0% single-customer revenue share",
                    "business_impact": "Revenue cliff risk if the top buyer stops purchasing.",
                    "suggested_action": (
                        "Expand buyer acquisition across broader geographic states and review "
                        "whether bulk-order concentration reflects B2B reseller behavior."
                    ),
                    "priority": "High" if top_cust_share >= 0.55 else "Medium",
                    "expected_outcome": (
                        "Measured dependency only; diversification requires broader customer reach."
                    ),
                }
            )

        # 6. Operational consistency / volatility
        if rev_cv >= 1.25 and int(row.get("active_months", 0)) >= 4:
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Operational Consistency",
                    "identified_issue": "High month-to-month revenue volatility",
                    "supporting_metric": (
                        f"Monthly revenue CV = {rev_cv:.2f} across {int(row.get('active_months', 0))} months"
                    ),
                    "measured_value": round(rev_cv, 2),
                    "benchmark_threshold": "CV < 1.25",
                    "business_impact": "Unpredictable inventory replenishment and cash-flow planning.",
                    "suggested_action": (
                        "Review stockout gaps across low-volume months and stabilize catalog availability."
                    ),
                    "priority": "Medium",
                    "expected_outcome": "Operational stability improvement; effect size depends on stock continuity.",
                }
            )

        # 7. Anomaly investigation trigger
        anom_cnt = anomaly_counts.get(sid, 0)
        if anom_cnt > 0:
            recs.append(
                {
                    "seller_id": sid,
                    "seller_state": state,
                    "issue_category": "Anomaly Investigation",
                    "identified_issue": "Unusual monthly operational shift detected",
                    "supporting_metric": f"{anom_cnt} statistical operational anomaly alert(s) flagged",
                    "measured_value": float(anom_cnt),
                    "benchmark_threshold": "0 unresolved anomalies",
                    "business_impact": "Potential unaddressed fulfillment, catalog, or demand disruption.",
                    "suggested_action": (
                        "Triage flagged months in the Anomaly Investigation workflow and document findings."
                    ),
                    "priority": "High" if anom_cnt >= 2 else "Medium",
                    "expected_outcome": "Improved operational visibility and faster root-cause remediation.",
                }
            )

    recs_df = pd.DataFrame(recs)
    if recs_df.empty:
        return recs_df

    recs_df["_prio"] = recs_df["priority"].map(PRIORITY_ORDER).fillna(9)
    recs_df = (
        recs_df.sort_values(["_prio", "measured_value"], ascending=[True, False])
        .drop(columns=["_prio"])
        .head(max_recommendations)
        .reset_index(drop=True)
    )
    return recs_df
