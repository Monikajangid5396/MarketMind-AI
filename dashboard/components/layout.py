"""Shared UI helpers, theme styling, and cached data loaders for MarketMind AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import streamlit as st

from src.merchant_analytics import (
    build_merchant_analytics,
    detect_merchant_anomalies,
    score_merchants,
)
from src.recommendations import generate_merchant_recommendations


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports" / "analysis"


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent dark enterprise header across all dashboard pages."""
    st.markdown(
        f"""
        <div style="margin-bottom: 14px;">
            <div class="eyebrow">{eyebrow}</div>
            <h2 style="margin: 0 0 4px 0;">{title}</h2>
            <div style="font-size: 13px; color: #8FA3BD;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading merchant intelligence and risk datasets...")
def load_merchant_platform_data() -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]
]:
    """Load precomputed merchant analytics or build directly from raw Olist CSVs."""
    scorecard_path = REPORTS_DIR / "merchant_scorecard.csv"
    monthly_path = REPORTS_DIR / "merchant_monthly_trends.csv"
    cat_path = REPORTS_DIR / "merchant_category_performance.csv"
    cm_path = REPORTS_DIR / "customer_merchant_summary.csv"
    risk_path = REPORTS_DIR / "merchant_risk_scores.csv"
    anom_path = REPORTS_DIR / "merchant_anomalies.csv"
    recs_path = REPORTS_DIR / "merchant_recommendations.csv"

    if (
        scorecard_path.exists()
        and monthly_path.exists()
        and cat_path.exists()
        and cm_path.exists()
        and risk_path.exists()
        and anom_path.exists()
        and recs_path.exists()
    ):
        scorecard = pd.read_csv(scorecard_path)
        monthly = pd.read_csv(monthly_path, parse_dates=["order_month"])
        category = pd.read_csv(cat_path)
        cust_merchant = pd.read_csv(cm_path)
        scored = pd.read_csv(risk_path)
        anomalies = pd.read_csv(anom_path)
        recs = pd.read_csv(recs_path)
        summary: Dict[str, object] = {
            "source": "precomputed_reports",
            "total_merchants": int(len(scorecard)),
            "tier_distribution": scored["risk_tier"].value_counts().to_dict(),
        }
        return scorecard, monthly, category, cust_merchant, scored, anomalies, {
            **summary,
            "recommendations": recs,
        }

    bundle = build_merchant_analytics(save_outputs=True, output_dir=REPORTS_DIR)
    scored, risk_summary = score_merchants(bundle.scorecard)
    anomalies = detect_merchant_anomalies(
        bundle.monthly_trends, scorecard_df=bundle.scorecard
    )
    recs = generate_merchant_recommendations(scored, anomalies_df=anomalies)

    scored.to_csv(risk_path, index=False)
    anomalies.to_csv(anom_path, index=False)
    recs.to_csv(recs_path, index=False)

    return (
        bundle.scorecard,
        bundle.monthly_trends,
        bundle.category_performance,
        bundle.customer_merchant_summary,
        scored,
        anomalies,
        {**risk_summary, "source": "computed_live", "recommendations": recs},
    )
