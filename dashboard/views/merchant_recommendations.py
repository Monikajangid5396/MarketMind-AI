"""Evidence-based Merchant Business Recommendations page."""

from __future__ import annotations

from typing import Callable

import plotly.express as px
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header
from src.security.rbac import Permission, has_permission


def render_merchant_recommendations_page(style_chart: Callable, user_role: str) -> None:
    render_page_header(
        "DECISION INTELLIGENCE",
        "Evidence-Based Merchant Recommendations",
        "Actionable recommendations grounded in measured merchant KPIs, separating observed metrics from estimated benefits.",
    )

    _, _, _, _, _, _, extra = load_merchant_platform_data()
    recs = extra["recommendations"]

    if recs.empty:
        st.info("No recommendations generated.")
        return

    prio_counts = recs["priority"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TOTAL RECOMMENDATIONS", f"{len(recs):,}")
    c2.metric("CRITICAL PRIORITY", f"{int(prio_counts.get('Critical', 0)):,}")
    c3.metric("HIGH PRIORITY", f"{int(prio_counts.get('High', 0)):,}")
    c4.metric("AFFECTED MERCHANTS", f"{recs['seller_id'].nunique():,}")

    st.divider()

    f1, f2, f3 = st.columns(3)
    with f1:
        cats = ["All"] + sorted(recs["issue_category"].unique().tolist())
        sel_cat = st.selectbox("Issue Category", cats, key="rec_cat_filter")
    with f2:
        prios = ["All", "Critical", "High", "Medium", "Low"]
        sel_prio = st.selectbox("Priority", prios, key="rec_prio_filter")
    with f3:
        states = ["All"] + sorted(recs["seller_state"].unique().tolist())
        sel_state = st.selectbox("Merchant State", states, key="rec_state_filter")

    filtered = recs.copy()
    if sel_cat != "All":
        filtered = filtered[filtered["issue_category"] == sel_cat]
    if sel_prio != "All":
        filtered = filtered[filtered["priority"] == sel_prio]
    if sel_state != "All":
        filtered = filtered[filtered["seller_state"] == sel_state]

    cat_summary = recs.groupby(["issue_category", "priority"], as_index=False)["seller_id"].count()
    fig = px.bar(
        cat_summary,
        x="issue_category",
        y="seller_id",
        color="priority",
        title="Recommendations by Category & Priority",
        labels={"seller_id": "Count", "issue_category": "Issue Category"},
        color_discrete_map={
            "Critical": "#EF4444",
            "High": "#F97316",
            "Medium": "#38D9F5",
            "Low": "#34D399",
        },
    )
    st.plotly_chart(style_chart(fig, 340), width="stretch", key="rec_category_bar")

    st.markdown('<div class="section-heading">Evidence-Backed Action Plan</div>', unsafe_allow_html=True)
    st.dataframe(filtered, hide_index=True, width="stretch")

    if has_permission(user_role, Permission.EXPORT_REPORTS):
        st.download_button(
            "Download Recommendations CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="marketmind_merchant_recommendations.csv",
            mime="text/csv",
            key="rec_download_csv",
        )
