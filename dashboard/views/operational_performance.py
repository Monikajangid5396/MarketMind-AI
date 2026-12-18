"""Operational Performance, Customer-Merchant & Predictive Analytics page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports" / "analysis"


def render_operational_performance_page(style_chart: Callable) -> None:
    render_page_header(
        "OPERATIONAL & PREDICTIVE ANALYTICS",
        "Operational Performance & Predictive Models",
        "Platform fulfillment reliability, customer-to-merchant dependency, and leak-free chronological ML evaluation.",
    )

    scorecard, _, _, cust_merchant_df, _, _, _ = load_merchant_platform_data()
    if scorecard.empty:
        st.info("No operational metrics available.")
        return

    total_orders = int(scorecard["total_orders"].sum())
    total_delivered = int(scorecard["delivered_orders"].sum())
    total_cancelled = int(scorecard["cancelled_orders"].sum())
    total_late = int(scorecard["late_delivered_orders"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CANCELLED ORDER RATE", f"{total_cancelled / max(total_orders, 1) * 100:.2f}%")
    c2.metric("LATE DELIVERY RATE", f"{total_late / max(total_delivered, 1) * 100:.2f}%")
    c3.metric("AVG REVIEW SCORE", f"{float(scorecard['avg_review_score'].mean()):.2f} / 5.0")
    c4.metric(
        "AVG TOP-BUYER CONCENTRATION",
        f"{float(scorecard['top_customer_revenue_share'].mean() * 100):.1f}%",
    )

    st.divider()

    # Customer-Merchant Relationship Analytics (privacy-safe state aggregation)
    st.markdown(
        '<div class="section-heading">Customer-to-Merchant Relationships (Aggregated, PII-Safe)</div>',
        unsafe_allow_html=True,
    )
    if not cust_merchant_df.empty:
        left, right = st.columns(2)
        with left:
            top_states = cust_merchant_df.sort_values("total_product_revenue", ascending=False).head(12)
            fig = px.bar(
                top_states.sort_values("total_product_revenue"),
                x="total_product_revenue",
                y="seller_state",
                orientation="h",
                color="repeat_pair_share_pct",
                title="Customer-Merchant Revenue & Repeat Share by Seller State",
                labels={
                    "total_product_revenue": "Product Revenue (R$)",
                    "seller_state": "Seller State",
                    "repeat_pair_share_pct": "Repeat Buyer Share (%)",
                },
                color_continuous_scale=["#2563EB", "#38D9F5"],
            )
            st.plotly_chart(style_chart(fig, 380), width="stretch", key="op_cm_state_bar")

        with right:
            st.dataframe(
                cust_merchant_df.sort_values("total_product_revenue", ascending=False).round(2),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Reported strictly at seller-state aggregate level; raw customer IDs are never exposed."
            )

    st.divider()

    # Predictive Analytics Section (real chronological evaluation results)
    st.markdown(
        '<div class="section-heading">Chronological Predictive Model Evaluations</div>',
        unsafe_allow_html=True,
    )
    summary_path = REPORTS_DIR / "merchant_pipeline_summary.json"
    delay_metrics_path = REPORTS_DIR / "delivery_delay_prediction_metrics.csv"
    delay_imp_path = REPORTS_DIR / "delivery_delay_feature_importance.csv"
    det_metrics_path = REPORTS_DIR / "merchant_deterioration_metrics.csv"
    det_imp_path = REPORTS_DIR / "merchant_deterioration_feature_importance.csv"

    if delay_metrics_path.exists() and det_metrics_path.exists():
        summary_meta = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.exists()
            else {}
        )
        t1, t2 = st.tabs(
            ["Order Delivery Delay Prediction", "Merchant Operational Deterioration"]
        )

        with t1:
            delay_meta = summary_meta.get("delivery_delay_eval", {})
            st.caption(
                f"Chronological 75/25 split (cutoff: {delay_meta.get('cutoff_date', 'N/A')}) | "
                f"Train: {delay_meta.get('train_rows', 0):,} orders | Test: {delay_meta.get('test_rows', 0):,} orders | "
                f"Test Positive Rate: {delay_meta.get('positive_rate_test_pct', 0)}%"
            )
            dm_df = pd.read_csv(delay_metrics_path)
            di_df = pd.read_csv(delay_imp_path)
            c_left, c_right = st.columns(2)
            with c_left:
                st.dataframe(dm_df, hide_index=True, width="stretch")
            with c_right:
                fig = px.bar(
                    di_df.head(10).sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Random Forest Feature Importance (Leak-Free Pre-Dispatch)",
                )
                st.plotly_chart(style_chart(fig, 320), width="stretch", key="op_delay_imp")

        with t2:
            det_meta = summary_meta.get("deterioration_eval", {})
            st.caption(
                f"Out-of-time evaluation (test cutoff: {det_meta.get('cutoff_date', 'N/A')}) | "
                f"Train Merchants: {det_meta.get('train_rows', 0):,} | Test Merchants: {det_meta.get('test_rows', 0):,} | "
                f"Test Deterioration Rate: {det_meta.get('positive_rate_test_pct', 0)}%"
            )
            det_df = pd.read_csv(det_metrics_path)
            det_i = pd.read_csv(det_imp_path)
            c_left, c_right = st.columns(2)
            with c_left:
                st.dataframe(det_df, hide_index=True, width="stretch")
            with c_right:
                fig = px.bar(
                    det_i.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Random Forest Feature Importance (Merchant Deterioration)",
                )
                st.plotly_chart(style_chart(fig, 320), width="stretch", key="op_det_imp")
    else:
        st.warning(
            "Predictive evaluation outputs not found. Run `python scripts/run_merchant_intelligence.py`."
        )
