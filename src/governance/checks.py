"""Data governance, quality monitoring, and freshness checks for MarketMind AI."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_ANALYSIS_DIR = PROJECT_ROOT / "reports" / "analysis"


EXPECTED_RAW_FILES = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
)

EXPECTED_ANALYTICS_ARTIFACTS = (
    PROCESSED_DIR / "monthly_sales.csv",
    PROCESSED_DIR / "forecast_cross_validation.csv",
    PROCESSED_DIR / "forecast_model_comparison.csv",
    REPORTS_ANALYSIS_DIR / "merchant_scorecard.csv",
    REPORTS_ANALYSIS_DIR / "merchant_risk_scores.csv",
    REPORTS_ANALYSIS_DIR / "merchant_anomalies.csv",
    REPORTS_ANALYSIS_DIR / "merchant_recommendations.csv",
)


def check_artifact_freshness() -> pd.DataFrame:
    """Inspect existence, row counts, file sizes, and last-modified timestamps."""
    rows: List[Dict[str, object]] = []

    for fname in EXPECTED_RAW_FILES:
        path = RAW_DIR / fname
        exists = path.exists()
        mtime = (
            datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            if exists
            else "Missing"
        )
        size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        rows.append(
            {
                "layer": "Raw Dataset",
                "artifact": fname,
                "status": "Available" if exists else "Missing",
                "size_mb": size_mb,
                "last_updated_utc": mtime,
            }
        )

    for path in EXPECTED_ANALYTICS_ARTIFACTS:
        exists = path.exists()
        mtime = (
            datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            if exists
            else "Not Generated"
        )
        size_mb = round(path.stat().st_size / (1024 * 1024), 3) if exists else 0.0
        rows.append(
            {
                "layer": "Processed / Analytics",
                "artifact": path.name,
                "status": "Available" if exists else "Pending",
                "size_mb": size_mb,
                "last_updated_utc": mtime,
            }
        )

    return pd.DataFrame(rows)


def run_data_quality_checks(
    scorecard_df: pd.DataFrame,
    reconciliation: Dict[str, float],
) -> pd.DataFrame:
    """Run automated governance assertions on computed merchant analytics."""
    checks: List[Dict[str, object]] = []

    checks.append(
        {
            "check_name": "Product Revenue Reconciliation (Zero Join Duplication)",
            "expected": f"Diff <= 0.05 R$ (raw: R${reconciliation.get('raw_product_revenue', 0):,.2f})",
            "observed": f"Diff = R${reconciliation.get('product_revenue_diff', 0):.4f}",
            "status": "PASS"
            if reconciliation.get("product_revenue_diff", 999.0) <= 0.05
            else "FAIL",
        }
    )

    checks.append(
        {
            "check_name": "Freight Value Reconciliation",
            "expected": f"Diff <= 0.05 R$ (raw: R${reconciliation.get('raw_freight_value', 0):,.2f})",
            "observed": f"Diff = R${reconciliation.get('freight_value_diff', 0):.4f}",
            "status": "PASS"
            if reconciliation.get("freight_value_diff", 999.0) <= 0.05
            else "FAIL",
        }
    )

    unique_sellers = int(scorecard_df["seller_id"].nunique()) if not scorecard_df.empty else 0
    checks.append(
        {
            "check_name": "Merchant Grain Uniqueness (1 row per seller_id)",
            "expected": f"{len(scorecard_df)} unique rows",
            "observed": f"{unique_sellers} unique seller_ids",
            "status": "PASS" if unique_sellers == len(scorecard_df) and len(scorecard_df) > 0 else "FAIL",
        }
    )

    neg_rev = int((scorecard_df["total_product_revenue"] < 0).sum()) if not scorecard_df.empty else 0
    checks.append(
        {
            "check_name": "Non-Negative Merchant Revenue",
            "expected": "0 negative records",
            "observed": f"{neg_rev} negative records",
            "status": "PASS" if neg_rev == 0 else "FAIL",
        }
    )

    out_of_bounds_rates = int(
        (
            (scorecard_df["cancellation_rate"] < 0)
            | (scorecard_df["cancellation_rate"] > 1)
            | (scorecard_df["delivery_delay_rate"] < 0)
            | (scorecard_df["delivery_delay_rate"] > 1)
        ).sum()
    ) if not scorecard_df.empty else 0
    checks.append(
        {
            "check_name": "Rate Bounds Check (0 <= rate <= 1)",
            "expected": "0 out-of-bounds rows",
            "observed": f"{out_of_bounds_rates} out-of-bounds rows",
            "status": "PASS" if out_of_bounds_rates == 0 else "FAIL",
        }
    )

    readonly_configured = bool(os.getenv("READONLY_DB_USER")) and bool(
        os.getenv("READONLY_DB_PASSWORD")
    )
    checks.append(
        {
            "check_name": "Dedicated Read-Only DB Role Configured",
            "expected": "READONLY_DB_USER & READONLY_DB_PASSWORD set",
            "observed": "Configured" if readonly_configured else "Not set (using fallback/admin guard)",
            "status": "PASS" if readonly_configured else "WARN",
        }
    )

    return pd.DataFrame(checks)
