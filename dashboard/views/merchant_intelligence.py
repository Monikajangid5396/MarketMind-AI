"""Merchant Intelligence dashboard page."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header
from src.security.rbac import Permission, has_permission


def render_merchant_intelligence_page(style_chart: Callable, user_role: str) -> None:
    render_page_header(
        "MERCHANT ANALYTICS",
        "Merchant Intelligence & Scorecard",
        "Seller-level revenue, order volume, fulfillment quality, category concentration, and monthly trends.",
    )

    scorecard, monthly, category_df, _, _, _, _ = load_merchant_platform_data()

    if scorecard.empty:
        st.info("No merchant records available.")
        return

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        states = ["All"] + sorted(scorecard["seller_state"].dropna().unique().tolist())
        selected_state = st.selectbox("Filter by Seller State", states, key="mi_state_filter")
    with f2:
        min_orders = st.slider("Minimum Orders", 1, 100, 1, key="mi_min_orders")
    with f3:
        top_n = st.selectbox("Top/Bottom N Merchants", [10, 15, 25], index=0, key="mi_top_n")

    filtered = scorecard[scorecard["total_orders"] >= min_orders].copy()
    if selected_state != "All":
        filtered = filtered[filtered["seller_state"] == selected_state]

    if filtered.empty:
        st.warning("No merchants match the selected filters.")
        return

    total_merchants = len(filtered)
    total_prod_rev = float(filtered["total_product_revenue"].sum())
    total_freight = float(filtered["total_freight_value"].sum())
    avg_review = float(filtered["avg_review_score"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ACTIVE MERCHANTS", f"{total_merchants:,}")
    c2.metric("PRODUCT REVENUE", f"R${total_prod_rev:,.2f}")
    c3.metric("FREIGHT VALUE", f"R${total_freight:,.2f}")
    c4.metric("AVG REVIEW SCORE", f"{avg_review:.2f} / 5.0")

    st.caption(
        "Financial distinction: Product Revenue sums `price` across order items without join duplication; "
        "Freight Value and Proportionally Allocated Payment Value are tracked separately."
    )
    st.divider()

    # Top & Bottom merchants + Category revenue concentration
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('<div class="section-heading">Top Merchants by Product Revenue</div>', unsafe_allow_html=True)
        top_m = filtered.sort_values("total_product_revenue", ascending=False).head(top_n).copy()
        top_m["short_id"] = top_m["seller_id"].str[:10] + "..."
        fig = px.bar(
            top_m.sort_values("total_product_revenue"),
            x="total_product_revenue",
            y="short_id",
            orientation="h",
            color="seller_state",
            labels={"total_product_revenue": "Product Revenue (R$)", "short_id": "Merchant ID"},
        )
        st.plotly_chart(style_chart(fig, 420), width="stretch", key="mi_top_merchants")

    with right:
        st.markdown('<div class="section-heading">Revenue by Merchant State</div>', unsafe_allow_html=True)
        state_rev = (
            filtered.groupby("seller_state", as_index=False)["total_product_revenue"]
            .sum()
            .sort_values("total_product_revenue", ascending=False)
            .head(10)
        )
        fig = px.pie(
            state_rev,
            names="seller_state",
            values="total_product_revenue",
            hole=0.65,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_chart(fig, 420), width="stretch", key="mi_state_pie")

    st.divider()

    # Monthly Platform-Wide Merchant Trend & Concentration Pareto
    t1, t2 = st.columns(2)
    with t1:
        st.markdown('<div class="section-heading">Monthly Merchant Revenue & Active Sellers</div>', unsafe_allow_html=True)
        m_subset = monthly[monthly["seller_id"].isin(filtered["seller_id"])].copy()
        m_agg = (
            m_subset.groupby("order_month", as_index=False)
            .agg(
                monthly_product_revenue=("monthly_product_revenue", "sum"),
                active_merchants=("seller_id", "nunique"),
            )
            .sort_values("order_month")
        )
        fig = px.area(
            m_agg,
            x="order_month",
            y="monthly_product_revenue",
            markers=True,
            labels={"order_month": "Month", "monthly_product_revenue": "Product Revenue (R$)"},
        )
        fig.update_traces(line=dict(color="#38D9F5", width=3), fillcolor="rgba(56,217,245,0.12)")
        st.plotly_chart(style_chart(fig, 360), width="stretch", key="mi_monthly_trend")

    with t2:
        st.markdown('<div class="section-heading">Category-Level Merchant Revenue</div>', unsafe_allow_html=True)
        cat_agg = (
            category_df[category_df["seller_id"].isin(filtered["seller_id"])]
            .groupby("category_english", as_index=False)
            .agg(revenue=("category_revenue", "sum"), merchants=("seller_id", "nunique"))
            .sort_values("revenue", ascending=False)
            .head(12)
        )
        fig = px.bar(
            cat_agg.sort_values("revenue"),
            x="revenue",
            y="category_english",
            orientation="h",
            color="merchants",
            labels={"revenue": "Revenue (R$)", "category_english": "Category"},
            color_continuous_scale=["#2563EB", "#38D9F5"],
        )
        st.plotly_chart(style_chart(fig, 360), width="stretch", key="mi_cat_bar")

    st.divider()

    # Merchant Comparison Tool
    st.markdown('<div class="section-heading">Side-by-Side Merchant Comparison</div>', unsafe_allow_html=True)
    top_candidates = filtered.head(50)["seller_id"].tolist()
    default_picks = top_candidates[:3] if len(top_candidates) >= 3 else top_candidates
    selected_compare = st.multiselect(
        "Select 2 to 5 Merchants to Compare",
        options=top_candidates,
        default=default_picks,
        max_selections=5,
        key="mi_compare_select",
    )
    if selected_compare:
        comp_df = filtered[filtered["seller_id"].isin(selected_compare)][
            [
                "seller_id",
                "seller_state",
                "total_orders",
                "total_product_revenue",
                "total_freight_value",
                "avg_order_value",
                "cancellation_rate_pct",
                "delivery_delay_rate_pct",
                "avg_review_score",
                "primary_category",
                "revenue_growth_pct",
            ]
        ]
        st.dataframe(comp_df, hide_index=True, width="stretch")

    st.divider()
    st.markdown('<div class="section-heading">Bottom Performers (by Avg Review Score) & Scorecard Table</div>', unsafe_allow_html=True)
    display_cols = [
        "seller_id",
        "seller_city",
        "seller_state",
        "total_orders",
        "total_product_revenue",
        "avg_order_value",
        "cancellation_rate_pct",
        "delivery_delay_rate_pct",
        "avg_review_score",
        "primary_category",
        "platform_revenue_share_pct",
    ]
    st.dataframe(filtered[display_cols].head(100), hide_index=True, width="stretch")

    if has_permission(user_role, Permission.EXPORT_REPORTS):
        st.download_button(
            "Download Filtered Merchant Scorecard CSV",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="marketmind_merchant_scorecard.csv",
            mime="text/csv",
            key="mi_download_csv",
        )
