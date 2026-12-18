"""Merchant feature engineering and business intelligence engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_ANALYSIS_DIR = PROJECT_ROOT / "reports" / "analysis"


@dataclass(frozen=True)
class MerchantDatasetBundle:
    """Container for validated merchant-level, monthly, and category analytics."""

    scorecard: pd.DataFrame
    monthly_trends: pd.DataFrame
    category_performance: pd.DataFrame
    customer_merchant_summary: pd.DataFrame
    reconciliation: Dict[str, float]


def _load_raw_tables(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Load required Olist raw CSV datasets cleanly."""
    required = {
        "orders": "olist_orders_dataset.csv",
        "order_items": "olist_order_items_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "products": "olist_products_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "category_translation": "product_category_name_translation.csv",
    }
    tables: Dict[str, pd.DataFrame] = {}
    for key, filename in required.items():
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required Olist dataset missing: {file_path}")
        tables[key] = pd.read_csv(file_path)
    return tables


def build_merchant_analytics(
    raw_dir: Path | str = RAW_DATA_DIR,
    save_outputs: bool = False,
    output_dir: Path | str = REPORTS_ANALYSIS_DIR,
) -> MerchantDatasetBundle:
    """Build merchant scorecards, monthly trends, category mix, and reconciliation.

    Prevents join duplication by aggregating payments and reviews to `order_id`
    before joining with `(order_id, seller_id)` aggregates, and distinguishes
    product revenue (`price`), freight value (`freight_value`), gross value,
    and proportionally allocated payment value.
    """
    tables = _load_raw_tables(Path(raw_dir))
    return build_merchant_analytics_from_frames(
        orders=tables["orders"],
        order_items=tables["order_items"],
        payments=tables["payments"],
        reviews=tables["reviews"],
        products=tables["products"],
        sellers=tables["sellers"],
        customers=tables["customers"],
        category_translation=tables["category_translation"],
        save_outputs=save_outputs,
        output_dir=output_dir,
    )


def build_merchant_analytics_from_frames(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame,
    reviews: pd.DataFrame,
    products: pd.DataFrame,
    sellers: pd.DataFrame,
    customers: pd.DataFrame,
    category_translation: Optional[pd.DataFrame] = None,
    save_outputs: bool = False,
    output_dir: Path | str = REPORTS_ANALYSIS_DIR,
) -> MerchantDatasetBundle:
    """Compute merchant intelligence tables from in-memory DataFrames (test-friendly)."""
    orders_df = orders.copy()
    items_df = order_items.copy()
    payments_df = payments.copy()
    reviews_df = reviews.copy()
    products_df = products.copy()
    sellers_df = sellers.copy()
    customers_df = customers.copy()

    # Normalize timestamps & numerics safely
    for col in (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ):
        orders_df[col] = pd.to_datetime(orders_df[col], errors="coerce")

    items_df["price"] = pd.to_numeric(items_df["price"], errors="coerce").fillna(0.0)
    items_df["freight_value"] = pd.to_numeric(
        items_df["freight_value"], errors="coerce"
    ).fillna(0.0)
    items_df["item_gross_value"] = items_df["price"] + items_df["freight_value"]

    payments_df["payment_value"] = pd.to_numeric(
        payments_df["payment_value"], errors="coerce"
    ).fillna(0.0)
    reviews_df["review_score"] = pd.to_numeric(
        reviews_df["review_score"], errors="coerce"
    )

    # Enrich products with English category names where available
    products_df["product_category_name"] = (
        products_df["product_category_name"].fillna("unknown").astype(str).str.strip()
    )
    if category_translation is not None and not category_translation.empty:
        trans = category_translation[
            ["product_category_name", "product_category_name_english"]
        ].drop_duplicates(subset=["product_category_name"])
        products_df = products_df.merge(trans, on="product_category_name", how="left")
        products_df["category_english"] = (
            products_df["product_category_name_english"]
            .fillna(products_df["product_category_name"])
            .replace("", "unknown")
        )
    else:
        products_df["category_english"] = products_df["product_category_name"]

    items_enriched = items_df.merge(
        products_df[["product_id", "category_english"]],
        on="product_id",
        how="left",
    )
    items_enriched["category_english"] = items_enriched["category_english"].fillna(
        "unknown"
    )

    # 1. Pre-aggregate order-level tables to prevent fan-out join duplication
    order_payments = (
        payments_df.groupby("order_id", as_index=False)["payment_value"]
        .sum()
        .rename(columns={"payment_value": "order_total_payment"})
    )
    order_reviews = (
        reviews_df.dropna(subset=["review_score"])
        .groupby("order_id", as_index=False)["review_score"]
        .mean()
        .rename(columns={"review_score": "order_review_score"})
    )
    order_totals = (
        items_enriched.groupby("order_id", as_index=False)["item_gross_value"]
        .sum()
        .rename(columns={"item_gross_value": "order_items_gross_total"})
    )

    # Map order_id -> customer_unique_id
    orders_enriched = orders_df.merge(
        customers_df[["customer_id", "customer_unique_id", "customer_state"]],
        on="customer_id",
        how="left",
    )

    # 2. Aggregate items to (seller_id, order_id) grain
    seller_orders = (
        items_enriched.groupby(["seller_id", "order_id"], as_index=False)
        .agg(
            items_sold=("order_item_id", "count"),
            product_revenue=("price", "sum"),
            freight_value=("freight_value", "sum"),
            gross_value=("item_gross_value", "sum"),
        )
    )

    seller_orders = (
        seller_orders.merge(
            orders_enriched[
                [
                    "order_id",
                    "customer_unique_id",
                    "customer_state",
                    "order_status",
                    "order_purchase_timestamp",
                    "order_delivered_customer_date",
                    "order_estimated_delivery_date",
                ]
            ],
            on="order_id",
            how="left",
        )
        .merge(order_totals, on="order_id", how="left")
        .merge(order_payments, on="order_id", how="left")
        .merge(order_reviews, on="order_id", how="left")
    )

    seller_orders["order_total_payment"] = seller_orders["order_total_payment"].fillna(0.0)
    seller_orders["allocated_payment_value"] = np.where(
        seller_orders["order_items_gross_total"] > 0,
        (seller_orders["gross_value"] / seller_orders["order_items_gross_total"])
        * seller_orders["order_total_payment"],
        0.0,
    )

    seller_orders["order_month"] = (
        seller_orders["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    )
    seller_orders["is_delivered"] = seller_orders["order_status"] == "delivered"
    seller_orders["is_cancelled"] = seller_orders["order_status"].isin(
        ["canceled", "unavailable"]
    )

    seller_orders["actual_delivery_days"] = np.where(
        seller_orders["is_delivered"]
        & seller_orders["order_delivered_customer_date"].notna()
        & seller_orders["order_purchase_timestamp"].notna(),
        (
            seller_orders["order_delivered_customer_date"]
            - seller_orders["order_purchase_timestamp"]
        ).dt.total_seconds()
        / 86400.0,
        np.nan,
    )

    seller_orders["delivery_delay_days"] = np.where(
        seller_orders["is_delivered"]
        & seller_orders["order_delivered_customer_date"].notna()
        & seller_orders["order_estimated_delivery_date"].notna(),
        (
            seller_orders["order_delivered_customer_date"].dt.normalize()
            - seller_orders["order_estimated_delivery_date"].dt.normalize()
        ).dt.days,
        np.nan,
    )
    seller_orders["is_late_delivery"] = seller_orders["is_delivered"] & (
        seller_orders["delivery_delay_days"] > 0
    )
    seller_orders["is_low_review"] = seller_orders["order_review_score"] <= 2.0

    # 3. Monthly merchant performance panel
    valid_monthly = seller_orders.dropna(subset=["order_month"]).copy()
    monthly_trends = (
        valid_monthly.groupby(["seller_id", "order_month"], as_index=False)
        .agg(
            monthly_orders=("order_id", "nunique"),
            monthly_delivered_orders=("is_delivered", "sum"),
            monthly_cancelled_orders=("is_cancelled", "sum"),
            monthly_late_orders=("is_late_delivery", "sum"),
            monthly_items_sold=("items_sold", "sum"),
            monthly_product_revenue=("product_revenue", "sum"),
            monthly_freight_value=("freight_value", "sum"),
            monthly_gross_value=("gross_value", "sum"),
            monthly_allocated_payment=("allocated_payment_value", "sum"),
            monthly_avg_review_score=("order_review_score", "mean"),
            monthly_avg_delivery_days=("actual_delivery_days", "mean"),
        )
        .sort_values(["seller_id", "order_month"])
        .reset_index(drop=True)
    )
    monthly_trends["monthly_cancellation_rate"] = np.where(
        monthly_trends["monthly_orders"] > 0,
        monthly_trends["monthly_cancelled_orders"] / monthly_trends["monthly_orders"],
        0.0,
    )
    monthly_trends["monthly_delay_rate"] = np.where(
        monthly_trends["monthly_delivered_orders"] > 0,
        monthly_trends["monthly_late_orders"]
        / monthly_trends["monthly_delivered_orders"],
        0.0,
    )

    # 4. Merchant stability & growth from monthly trends
    stability_rows = []
    for seller_id, grp in monthly_trends.groupby("seller_id"):
        grp = grp.sort_values("order_month")
        rev_series = grp["monthly_product_revenue"].astype(float).values
        ord_series = grp["monthly_orders"].astype(float).values
        mean_rev = float(np.mean(rev_series)) if len(rev_series) else 0.0
        std_rev = float(np.std(rev_series, ddof=1)) if len(rev_series) > 1 else 0.0
        rev_cv = std_rev / mean_rev if mean_rev > 0 else 0.0

        # Split active timeline into prior vs recent half for growth comparison
        if len(grp) >= 4:
            mid = len(grp) // 2
            prior_rev = float(np.mean(rev_series[:mid]))
            recent_rev = float(np.mean(rev_series[mid:]))
            prior_ord = float(np.mean(ord_series[:mid]))
            recent_ord = float(np.mean(ord_series[mid:]))
            rev_growth = (
                (recent_rev - prior_rev) / prior_rev * 100.0 if prior_rev > 0 else 0.0
            )
            ord_growth = (
                (recent_ord - prior_ord) / prior_ord * 100.0 if prior_ord > 0 else 0.0
            )
        else:
            rev_growth = np.nan
            ord_growth = np.nan

        stability_rows.append(
            {
                "seller_id": seller_id,
                "revenue_cv": round(rev_cv, 4),
                "revenue_growth_pct": round(rev_growth, 2)
                if np.isfinite(rev_growth)
                else np.nan,
                "order_growth_pct": round(ord_growth, 2)
                if np.isfinite(ord_growth)
                else np.nan,
            }
        )
    stability_df = pd.DataFrame(stability_rows)

    # 5. Category-level merchant performance & category concentration (HHI)
    category_performance = (
        items_enriched.groupby(["seller_id", "category_english"], as_index=False)
        .agg(
            category_orders=("order_id", "nunique"),
            category_units=("order_item_id", "count"),
            category_revenue=("price", "sum"),
            category_freight=("freight_value", "sum"),
        )
        .sort_values(["seller_id", "category_revenue"], ascending=[True, False])
        .reset_index(drop=True)
    )

    seller_cat_totals = category_performance.groupby("seller_id")[
        "category_revenue"
    ].transform("sum")
    category_performance["category_revenue_share"] = np.where(
        seller_cat_totals > 0,
        category_performance["category_revenue"] / seller_cat_totals,
        0.0,
    )

    cat_summary = (
        category_performance.groupby("seller_id", as_index=False)
        .agg(
            category_count=("category_english", "nunique"),
            primary_category=("category_english", "first"),
            primary_category_share=("category_revenue_share", "first"),
            category_hhi=(
                "category_revenue_share",
                lambda x: float(np.sum(np.square(x))),
            ),
        )
    )

    # 6. Customer-to-merchant concentration & repeat behavior (privacy-safe aggregation)
    valid_cust = seller_orders.dropna(subset=["customer_unique_id"]).copy()
    cust_merchant = (
        valid_cust.groupby(["seller_id", "customer_unique_id"], as_index=False)
        .agg(
            customer_orders=("order_id", "nunique"),
            customer_revenue=("product_revenue", "sum"),
        )
    )
    merchant_rev_sum = cust_merchant.groupby("seller_id")["customer_revenue"].transform(
        "sum"
    )
    cust_merchant["customer_rev_share"] = np.where(
        merchant_rev_sum > 0,
        cust_merchant["customer_revenue"] / merchant_rev_sum,
        0.0,
    )
    cust_merchant["is_repeat_for_merchant"] = cust_merchant["customer_orders"] > 1

    cust_conc_summary = (
        cust_merchant.sort_values(
            ["seller_id", "customer_revenue"], ascending=[True, False]
        )
        .groupby("seller_id", as_index=False)
        .agg(
            unique_customers=("customer_unique_id", "nunique"),
            repeat_customers=("is_repeat_for_merchant", "sum"),
            repeat_customer_revenue=(
                "customer_revenue",
                lambda s: float(
                    s[cust_merchant.loc[s.index, "is_repeat_for_merchant"]].sum()
                ),
            ),
            top_customer_revenue_share=("customer_rev_share", "first"),
        )
    )
    cust_conc_summary["repeat_customer_rate_pct"] = np.where(
        cust_conc_summary["unique_customers"] > 0,
        cust_conc_summary["repeat_customers"]
        / cust_conc_summary["unique_customers"]
        * 100.0,
        0.0,
    )

    # Customer-merchant summary (aggregated by seller_state & repeat status, no raw IDs exposed)
    customer_merchant_summary = (
        cust_merchant.merge(
            sellers_df[["seller_id", "seller_state"]], on="seller_id", how="left"
        )
        .groupby("seller_state", as_index=False)
        .agg(
            merchants=("seller_id", "nunique"),
            customer_merchant_pairs=("customer_unique_id", "count"),
            repeat_pairs=("is_repeat_for_merchant", "sum"),
            total_product_revenue=("customer_revenue", "sum"),
            repeat_pair_revenue=(
                "customer_revenue",
                lambda s: float(
                    s[cust_merchant.loc[s.index, "is_repeat_for_merchant"]].sum()
                ),
            ),
        )
    )
    customer_merchant_summary["repeat_pair_share_pct"] = np.where(
        customer_merchant_summary["customer_merchant_pairs"] > 0,
        customer_merchant_summary["repeat_pairs"]
        / customer_merchant_summary["customer_merchant_pairs"]
        * 100.0,
        0.0,
    )

    # 7. Final Merchant Scorecard
    scorecard = (
        seller_orders.groupby("seller_id", as_index=False)
        .agg(
            total_orders=("order_id", "nunique"),
            delivered_orders=("is_delivered", "sum"),
            cancelled_orders=("is_cancelled", "sum"),
            total_items_sold=("items_sold", "sum"),
            total_product_revenue=("product_revenue", "sum"),
            total_freight_value=("freight_value", "sum"),
            total_gross_value=("gross_value", "sum"),
            total_allocated_payment=("allocated_payment_value", "sum"),
            late_delivered_orders=("is_late_delivery", "sum"),
            avg_delivery_days=("actual_delivery_days", "mean"),
            avg_late_delay_days=(
                "delivery_delay_days",
                lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0,
            ),
            reviewed_orders=("order_review_score", "count"),
            avg_review_score=("order_review_score", "mean"),
            low_review_orders=("is_low_review", "sum"),
            customer_states_served=("customer_state", "nunique"),
            active_months=("order_month", "nunique"),
            first_order_date=("order_purchase_timestamp", "min"),
            last_order_date=("order_purchase_timestamp", "max"),
        )
    )

    scorecard = (
        sellers_df[["seller_id", "seller_city", "seller_state"]]
        .merge(scorecard, on="seller_id", how="inner")
        .merge(stability_df, on="seller_id", how="left")
        .merge(cat_summary, on="seller_id", how="left")
        .merge(cust_conc_summary, on="seller_id", how="left")
    )

    scorecard["avg_order_value"] = np.where(
        scorecard["total_orders"] > 0,
        scorecard["total_product_revenue"] / scorecard["total_orders"],
        0.0,
    )
    scorecard["cancellation_rate"] = np.where(
        scorecard["total_orders"] > 0,
        scorecard["cancelled_orders"] / scorecard["total_orders"],
        0.0,
    )
    scorecard["delivery_delay_rate"] = np.where(
        scorecard["delivered_orders"] > 0,
        scorecard["late_delivered_orders"] / scorecard["delivered_orders"],
        0.0,
    )
    scorecard["low_review_rate"] = np.where(
        scorecard["reviewed_orders"] > 0,
        scorecard["low_review_orders"] / scorecard["reviewed_orders"],
        0.0,
    )

    total_platform_rev = float(scorecard["total_product_revenue"].sum())
    scorecard["platform_revenue_share_pct"] = np.where(
        total_platform_rev > 0,
        scorecard["total_product_revenue"] / total_platform_rev * 100.0,
        0.0,
    )

    # Round float metrics cleanly
    round_cols = [
        "total_product_revenue",
        "total_freight_value",
        "total_gross_value",
        "total_allocated_payment",
        "avg_order_value",
        "avg_delivery_days",
        "avg_late_delay_days",
        "avg_review_score",
        "primary_category_share",
        "category_hhi",
        "top_customer_revenue_share",
        "repeat_customer_rate_pct",
        "repeat_customer_revenue",
        "platform_revenue_share_pct",
    ]
    for col in round_cols:
        if col in scorecard.columns:
            scorecard[col] = scorecard[col].round(4 if "rate" in col or "share" in col or "hhi" in col else 2)

    scorecard["cancellation_rate_pct"] = (scorecard["cancellation_rate"] * 100.0).round(2)
    scorecard["delivery_delay_rate_pct"] = (scorecard["delivery_delay_rate"] * 100.0).round(2)
    scorecard["low_review_rate_pct"] = (scorecard["low_review_rate"] * 100.0).round(2)

    scorecard = scorecard.sort_values(
        "total_product_revenue", ascending=False
    ).reset_index(drop=True)

    # 8. Reconciliation check against raw order_items to prove zero join duplication
    raw_product_total = float(items_df["price"].sum())
    raw_freight_total = float(items_df["freight_value"].sum())
    scorecard_product_total = float(scorecard["total_product_revenue"].sum())
    scorecard_freight_total = float(scorecard["total_freight_value"].sum())

    reconciliation = {
        "raw_product_revenue": round(raw_product_total, 2),
        "scorecard_product_revenue": round(scorecard_product_total, 2),
        "product_revenue_diff": round(abs(raw_product_total - scorecard_product_total), 4),
        "raw_freight_value": round(raw_freight_total, 2),
        "scorecard_freight_value": round(scorecard_freight_total, 2),
        "freight_value_diff": round(abs(raw_freight_total - scorecard_freight_total), 4),
        "total_merchants": int(len(scorecard)),
        "total_unique_orders_with_items": int(items_df["order_id"].nunique()),
    }

    if save_outputs:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        scorecard.to_csv(out_path / "merchant_scorecard.csv", index=False)
        monthly_trends.to_csv(out_path / "merchant_monthly_trends.csv", index=False)
        category_performance.to_csv(
            out_path / "merchant_category_performance.csv", index=False
        )
        customer_merchant_summary.to_csv(
            out_path / "customer_merchant_summary.csv", index=False
        )

    return MerchantDatasetBundle(
        scorecard=scorecard,
        monthly_trends=monthly_trends,
        category_performance=category_performance,
        customer_merchant_summary=customer_merchant_summary,
        reconciliation=reconciliation,
    )
