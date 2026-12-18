"""Merchant Operational Risk Monitoring dashboard page."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header
from src.security.rbac import Permission, has_permission


def render_merchant_risk_page(style_chart: Callable, user_role: str) -> None:
    render_page_header(
        "OPERATIONAL RISK ANALYTICS",
        "Merchant Operational Risk Monitoring",
        "Explainable multi-factor merchant operational risk indicator scoring with small-sample safeguards.",
    )

    st.warning(
        "**Governance Disclaimer:** This module is an **Operational Risk Indicator Framework** based on "
        "cancellations, delivery delays, low customer reviews, revenue volatility, and concentration. "
        "The Olist dataset contains **no confirmed fraud, AML, or financial crime labels**."
    )

    _, monthly, _, _, scored, _, _ = load_merchant_platform_data()
    if scored.empty:
        st.info("No merchant risk scores available.")
        return

    tier_counts = scored["risk_tier"].value_counts()
    high_crit = int(tier_counts.get("High", 0) + tier_counts.get("Critical", 0))
    mod_count = int(tier_counts.get("Moderate", 0))
    iso_outliers = int(scored["isolation_forest_outlier"].sum()) if "isolation_forest_outlier" in scored.columns else 0
    insuff_count = int(tier_counts.get("Insufficient Data", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("HIGH & CRITICAL RISK", f"{high_crit:,}")
    c2.metric("MODERATE RISK", f"{mod_count:,}")
    c3.metric("ISOLATION FOREST OUTLIERS", f"{iso_outliers:,}")
    c4.metric("INSUFFICIENT DATA (<3 ORDERS)", f"{insuff_count:,}")

    st.divider()

    f1, f2, f3 = st.columns(3)
    with f1:
        tiers = ["All", "Critical", "High", "Moderate", "Low", "Insufficient Data"]
        sel_tier = st.selectbox("Filter Risk Tier", tiers, key="risk_tier_filter")
    with f2:
        states = ["All"] + sorted(scored["seller_state"].dropna().unique().tolist())
        sel_state = st.selectbox("Filter State", states, key="risk_state_filter")
    with f3:
        min_ord = st.slider("Min Orders", 1, 50, 1, key="risk_min_orders")

    filtered = scored[scored["total_orders"] >= min_ord].copy()
    if sel_tier != "All":
        filtered = filtered[filtered["risk_tier"] == sel_tier]
    if sel_state != "All":
        filtered = filtered[filtered["seller_state"] == sel_state]

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-heading">Risk Tier Distribution</div>', unsafe_allow_html=True)
        tier_df = scored["risk_tier"].value_counts().reset_index()
        tier_df.columns = ["risk_tier", "merchants"]
        fig = px.pie(
            tier_df,
            names="risk_tier",
            values="merchants",
            hole=0.65,
            color="risk_tier",
            color_discrete_map={
                "Critical": "#EF4444",
                "High": "#F97316",
                "Moderate": "#FACC15",
                "Low": "#34D399",
                "Insufficient Data": "#64748B",
            },
        )
        st.plotly_chart(style_chart(fig, 360), width="stretch", key="risk_tier_pie")

    with right:
        st.markdown('<div class="section-heading">Risk Score Distribution (Scored Merchants)</div>', unsafe_allow_html=True)
        valid_scores = scored.dropna(subset=["operational_risk_score"])
        fig = px.histogram(
            valid_scores,
            x="operational_risk_score",
            color="risk_tier",
            nbins=25,
            labels={"operational_risk_score": "Operational Risk Score (0-100)"},
            color_discrete_map={
                "Critical": "#EF4444",
                "High": "#F97316",
                "Moderate": "#FACC15",
                "Low": "#34D399",
            },
        )
        st.plotly_chart(style_chart(fig, 360), width="stretch", key="risk_score_hist")

    st.divider()
    st.markdown('<div class="section-heading">Explainable Merchant Risk Drill-Down</div>', unsafe_allow_html=True)

    if not filtered.empty:
        drill_options = filtered.head(100)["seller_id"].tolist()
        selected_seller = st.selectbox(
            "Inspect Merchant Risk Breakdown",
            options=drill_options,
            key="risk_drill_seller",
        )
        row = filtered[filtered["seller_id"] == selected_seller].iloc[0]
        st.info(
            f"**Merchant `{selected_seller}`** ({row['seller_city']}, {row['seller_state']}) — "
            f"Tier: **{row['risk_tier']}** | Score: **{row['operational_risk_score']}** | "
            f"Orders: **{int(row['total_orders'])}** | Credibility Factor: **{row.get('credibility_factor', 1.0)}**\n\n"
            f"{row['risk_explanation']}"
        )

        contrib_data = pd.DataFrame(
            {
                "Risk Factor": [
                    "Cancellation Rate",
                    "Delivery Delay Rate",
                    "Low Review Rate",
                    "Revenue Volatility",
                    "Concentration Risk",
                    "Performance Deterioration",
                ],
                "Point Contribution": [
                    float(row.get("contrib_cancellation", 0.0)),
                    float(row.get("contrib_delivery_delay", 0.0)),
                    float(row.get("contrib_low_review", 0.0)),
                    float(row.get("contrib_instability", 0.0)),
                    float(row.get("contrib_concentration", 0.0)),
                    float(row.get("contrib_deterioration", 0.0)),
                ],
            }
        )
        d1, d2 = st.columns(2)
        with d1:
            c_fig = px.bar(
                contrib_data.sort_values("Point Contribution"),
                x="Point Contribution",
                y="Risk Factor",
                orientation="h",
                title="Feature Contributions to Risk Score",
                color="Point Contribution",
                color_continuous_scale=["#38D9F5", "#EF4444"],
            )
            st.plotly_chart(style_chart(c_fig, 330), width="stretch", key="risk_contrib_bar")
        with d2:
            m_seller = monthly[monthly["seller_id"] == selected_seller].sort_values("order_month")
            if not m_seller.empty:
                m_fig = px.line(
                    m_seller,
                    x="order_month",
                    y="monthly_product_revenue",
                    markers=True,
                    title="Merchant Monthly Revenue Trend",
                    labels={"order_month": "Month", "monthly_product_revenue": "Revenue (R$)"},
                )
                st.plotly_chart(style_chart(m_fig, 330), width="stretch", key="risk_seller_trend")

    st.markdown('<div class="section-heading">Merchant Risk Leaderboard</div>', unsafe_allow_html=True)
    cols = [
        "seller_id",
        "seller_state",
        "total_orders",
        "total_product_revenue",
        "operational_risk_score",
        "risk_tier",
        "primary_risk_driver",
        "cancellation_rate_pct",
        "delivery_delay_rate_pct",
        "avg_review_score",
        "isolation_forest_outlier",
    ]
    st.dataframe(filtered[cols].head(100), hide_index=True, width="stretch")

    if has_permission(user_role, Permission.EXPORT_REPORTS):
        st.download_button(
            "Download Risk Scores CSV",
            data=filtered[cols].to_csv(index=False).encode("utf-8"),
            file_name="marketmind_merchant_risk_scores.csv",
            mime="text/csv",
            key="risk_download_csv",
        )
