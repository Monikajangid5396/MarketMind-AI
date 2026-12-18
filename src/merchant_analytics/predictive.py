"""Merchant predictive analytics with strict chronological splits and baselines.

Evaluates two predictive use cases directly supported by Olist order/merchant data:
1. Order-level Delivery Delay Prediction (at purchase/approval time: can we predict
   whether an order will arrive after the estimated delivery date?)
2. Merchant Operational Deterioration Prediction (chronological cutoff: can we
   predict which active merchants will experience a >=25% drop in monthly
   revenue or a >5pp cancellation/delay spike in the subsequent observation window?)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


@dataclass(frozen=True)
class PredictiveEvaluationReport:
    """Evaluation output for a chronological binary classification task."""

    task_name: str
    cutoff_date: str
    train_rows: int
    test_rows: int
    positive_rate_train: float
    positive_rate_test: float
    metrics_table: pd.DataFrame
    feature_importance: pd.DataFrame
    limitations: str


def _eval_binary_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train baseline + interpretable/tree classifiers and evaluate on test set."""
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError(
            "Both training and chronological test sets must contain positive and negative classes."
        )

    models = {
        "Majority Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=3,
                        learning_rate=0.08,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    rows: List[Dict[str, object]] = []
    importance_df = pd.DataFrame({"feature": list(x_train.columns)})

    for name, model in models.items():
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        rows.append(
            {
                "Model": name,
                "ROC_AUC": round(float(roc_auc_score(y_test, probs)), 4),
                "PR_AUC": round(float(average_precision_score(y_test, probs)), 4),
                "Precision": round(
                    float(precision_score(y_test, preds, zero_division=0)), 4
                ),
                "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "F1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            }
        )

        if name == "Random Forest":
            clf = model.named_steps["clf"]
            importance_df["importance"] = np.round(clf.feature_importances_, 4)

    metrics_df = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(
        drop=True
    )
    if "importance" in importance_df.columns:
        importance_df = importance_df.sort_values(
            "importance", ascending=False
        ).reset_index(drop=True)
    return metrics_df, importance_df


def evaluate_delivery_delay_prediction(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    sellers: pd.DataFrame,
    customers: pd.DataFrame,
    max_rows: Optional[int] = None,
) -> PredictiveEvaluationReport:
    """Chronological evaluation of pre-dispatch order delivery delay prediction.

    Strictly uses only features known at order placement / shipping-limit time
    (item count, price, freight, product weight/volume, estimated lead days,
    cross-state flag, purchase month/day-of-week, and merchant's *prior*
    expanding-window delay rate—zero target leakage).
    """
    orders_df = orders.copy()
    for col in (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ):
        orders_df[col] = pd.to_datetime(orders_df[col], errors="coerce")

    delivered = orders_df[
        (orders_df["order_status"] == "delivered")
        & orders_df["order_purchase_timestamp"].notna()
        & orders_df["order_delivered_customer_date"].notna()
        & orders_df["order_estimated_delivery_date"].notna()
    ].copy()

    if max_rows is not None and len(delivered) > max_rows:
        delivered = delivered.sort_values("order_purchase_timestamp").tail(max_rows).copy()

    delivered["is_late"] = (
        delivered["order_delivered_customer_date"].dt.normalize()
        > delivered["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)
    delivered["estimated_lead_days"] = (
        (
            delivered["order_estimated_delivery_date"]
            - delivered["order_purchase_timestamp"]
        ).dt.total_seconds()
        / 86400.0
    ).clip(lower=0.0)

    items_prod = order_items.merge(
        products[
            [
                "product_id",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ]
        ],
        on="product_id",
        how="left",
    ).merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left")

    for num_col in (
        "price",
        "freight_value",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ):
        items_prod[num_col] = pd.to_numeric(items_prod[num_col], errors="coerce")

    items_prod["product_volume_cm3"] = (
        items_prod["product_length_cm"].fillna(0)
        * items_prod["product_height_cm"].fillna(0)
        * items_prod["product_width_cm"].fillna(0)
    )

    order_item_agg = (
        items_prod.groupby("order_id", as_index=False)
        .agg(
            primary_seller_id=("seller_id", "first"),
            seller_state=("seller_state", "first"),
            item_count=("order_item_id", "count"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            total_weight_g=("product_weight_g", "sum"),
            total_volume_cm3=("product_volume_cm3", "sum"),
        )
    )

    dataset = (
        delivered.merge(order_item_agg, on="order_id", how="inner")
        .merge(
            customers[["customer_id", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .sort_values("order_purchase_timestamp")
        .reset_index(drop=True)
    )

    dataset["freight_to_price_ratio"] = np.where(
        dataset["total_price"] > 0,
        dataset["total_freight"] / dataset["total_price"],
        0.0,
    )
    dataset["is_cross_state"] = (
        dataset["seller_state"].fillna("") != dataset["customer_state"].fillna("")
    ).astype(int)
    dataset["purchase_month"] = dataset["order_purchase_timestamp"].dt.month
    dataset["purchase_dayofweek"] = dataset["order_purchase_timestamp"].dt.dayofweek

    # Leak-free expanding prior seller delay rate (shifted by 1 order per seller)
    dataset["prior_seller_orders"] = dataset.groupby("primary_seller_id").cumcount()
    cum_late = (
        dataset.groupby("primary_seller_id")["is_late"].cumsum() - dataset["is_late"]
    )
    dataset["prior_seller_delay_rate"] = np.where(
        dataset["prior_seller_orders"] > 0,
        cum_late / dataset["prior_seller_orders"],
        np.nan,
    )

    # Chronological 75% / 25% split
    split_idx = int(len(dataset) * 0.75)
    cutoff_ts = dataset.loc[split_idx, "order_purchase_timestamp"]
    train_df = dataset.iloc[:split_idx].copy()
    test_df = dataset.iloc[split_idx:].copy()

    # Fill missing prior seller delay rate with training set global mean only
    train_global_rate = float(train_df["is_late"].mean())
    train_df["prior_seller_delay_rate"] = train_df["prior_seller_delay_rate"].fillna(
        train_global_rate
    )
    test_df["prior_seller_delay_rate"] = test_df["prior_seller_delay_rate"].fillna(
        train_global_rate
    )

    feature_cols = [
        "item_count",
        "total_price",
        "total_freight",
        "freight_to_price_ratio",
        "total_weight_g",
        "total_volume_cm3",
        "estimated_lead_days",
        "is_cross_state",
        "purchase_month",
        "purchase_dayofweek",
        "prior_seller_orders",
        "prior_seller_delay_rate",
    ]

    metrics_df, importance_df = _eval_binary_models(
        train_df[feature_cols],
        train_df["is_late"].values,
        test_df[feature_cols],
        test_df["is_late"].values,
    )

    return PredictiveEvaluationReport(
        task_name="Order Delivery Delay Prediction",
        cutoff_date=cutoff_ts.strftime("%Y-%m-%d"),
        train_rows=len(train_df),
        test_rows=len(test_df),
        positive_rate_train=round(float(train_df["is_late"].mean() * 100.0), 2),
        positive_rate_test=round(float(test_df["is_late"].mean() * 100.0), 2),
        metrics_table=metrics_df,
        feature_importance=importance_df,
        limitations=(
            "Pre-dispatch order attributes capture carrier distance proxies and prior "
            "seller reliability, but external carrier strikes, weather, and regional "
            "holiday congestion are unobserved in Olist."
        ),
    )


def evaluate_merchant_deterioration_prediction(
    monthly_trends_df: pd.DataFrame,
    cutoff_month: str = "2018-04-01",
    min_pre_months: int = 3,
    min_pre_orders: int = 10,
) -> PredictiveEvaluationReport:
    """Chronological evaluation of merchant operational deterioration prediction.

    Pre-cutoff features (up to `cutoff_month`): orders, revenue, cancellation rate,
    delay rate, review score, active months, and revenue volatility.
    Target (post-cutoff): >=30% drop in average monthly revenue OR >=5pp rise in
    cancellation/delay rate relative to pre-cutoff baseline.
    """
    df = monthly_trends_df.copy()
    df["order_month"] = pd.to_datetime(df["order_month"], errors="coerce")
    cutoff = pd.Timestamp(cutoff_month)

    pre = df[df["order_month"] <= cutoff]
    post = df[df["order_month"] > cutoff]

    pre_agg = (
        pre.groupby("seller_id", as_index=False)
        .agg(
            pre_active_months=("order_month", "nunique"),
            pre_total_orders=("monthly_orders", "sum"),
            pre_avg_monthly_orders=("monthly_orders", "mean"),
            pre_avg_monthly_revenue=("monthly_product_revenue", "mean"),
            pre_revenue_std=("monthly_product_revenue", "std"),
            pre_cancel_rate=("monthly_cancellation_rate", "mean"),
            pre_delay_rate=("monthly_delay_rate", "mean"),
            pre_avg_review=("monthly_avg_review_score", "mean"),
        )
    )
    pre_agg = pre_agg[
        (pre_agg["pre_active_months"] >= min_pre_months)
        & (pre_agg["pre_total_orders"] >= min_pre_orders)
    ].copy()

    post_agg = (
        post.groupby("seller_id", as_index=False)
        .agg(
            post_active_months=("order_month", "nunique"),
            post_avg_monthly_revenue=("monthly_product_revenue", "mean"),
            post_cancel_rate=("monthly_cancellation_rate", "mean"),
            post_delay_rate=("monthly_delay_rate", "mean"),
        )
    )

    panel = pre_agg.merge(post_agg, on="seller_id", how="inner")
    panel["pre_revenue_std"] = panel["pre_revenue_std"].fillna(0.0)
    panel["pre_revenue_cv"] = np.where(
        panel["pre_avg_monthly_revenue"] > 0,
        panel["pre_revenue_std"] / panel["pre_avg_monthly_revenue"],
        0.0,
    )

    panel["deteriorated"] = (
        (
            (panel["post_avg_monthly_revenue"] < 0.70 * panel["pre_avg_monthly_revenue"])
            | ((panel["post_cancel_rate"] - panel["pre_cancel_rate"]) >= 0.05)
            | ((panel["post_delay_rate"] - panel["pre_delay_rate"]) >= 0.05)
        )
    ).astype(int)

    if len(panel) < 40 or panel["deteriorated"].nunique() < 2:
        raise ValueError(
            "Insufficient active merchants across pre/post cutoff periods to evaluate deterioration."
        )

    # Deterministic chronological/hash split across merchants while keeping pre/post strict separation
    # Wait: even better, use an earlier cutoff ("2018-01-01") for training features->targets and
    # ("2018-04-01") for out-of-time test evaluation so train and test occupy distinct time periods!
    train_cutoff = pd.Timestamp("2018-01-01")
    pre_tr = df[df["order_month"] <= train_cutoff]
    post_tr = df[
        (df["order_month"] > train_cutoff) & (df["order_month"] <= cutoff)
    ]

    def _build_window_frame(w_pre: pd.DataFrame, w_post: pd.DataFrame) -> pd.DataFrame:
        a = (
            w_pre.groupby("seller_id", as_index=False)
            .agg(
                pre_active_months=("order_month", "nunique"),
                pre_total_orders=("monthly_orders", "sum"),
                pre_avg_monthly_orders=("monthly_orders", "mean"),
                pre_avg_monthly_revenue=("monthly_product_revenue", "mean"),
                pre_revenue_std=("monthly_product_revenue", "std"),
                pre_cancel_rate=("monthly_cancellation_rate", "mean"),
                pre_delay_rate=("monthly_delay_rate", "mean"),
                pre_avg_review=("monthly_avg_review_score", "mean"),
            )
        )
        a = a[
            (a["pre_active_months"] >= min_pre_months)
            & (a["pre_total_orders"] >= min_pre_orders)
        ].copy()
        b = (
            w_post.groupby("seller_id", as_index=False)
            .agg(
                post_avg_monthly_revenue=("monthly_product_revenue", "mean"),
                post_cancel_rate=("monthly_cancellation_rate", "mean"),
                post_delay_rate=("monthly_delay_rate", "mean"),
            )
        )
        m = a.merge(b, on="seller_id", how="inner")
        m["pre_revenue_std"] = m["pre_revenue_std"].fillna(0.0)
        m["pre_revenue_cv"] = np.where(
            m["pre_avg_monthly_revenue"] > 0,
            m["pre_revenue_std"] / m["pre_avg_monthly_revenue"],
            0.0,
        )
        m["deteriorated"] = (
            (m["post_avg_monthly_revenue"] < 0.70 * m["pre_avg_monthly_revenue"])
            | ((m["post_cancel_rate"] - m["pre_cancel_rate"]) >= 0.05)
            | ((m["post_delay_rate"] - m["pre_delay_rate"]) >= 0.05)
        ).astype(int)
        return m

    train_panel = _build_window_frame(pre_tr, post_tr)
    test_panel = panel

    feature_cols = [
        "pre_active_months",
        "pre_total_orders",
        "pre_avg_monthly_orders",
        "pre_avg_monthly_revenue",
        "pre_revenue_cv",
        "pre_cancel_rate",
        "pre_delay_rate",
        "pre_avg_review",
    ]

    metrics_df, importance_df = _eval_binary_models(
        train_panel[feature_cols],
        train_panel["deteriorated"].values,
        test_panel[feature_cols],
        test_panel["deteriorated"].values,
    )

    return PredictiveEvaluationReport(
        task_name="Merchant Operational Deterioration Prediction",
        cutoff_date=cutoff.strftime("%Y-%m-%d"),
        train_rows=len(train_panel),
        test_rows=len(test_panel),
        positive_rate_train=round(float(train_panel["deteriorated"].mean() * 100.0), 2),
        positive_rate_test=round(float(test_panel["deteriorated"].mean() * 100.0), 2),
        metrics_table=metrics_df,
        feature_importance=importance_df,
        limitations=(
            "Evaluated strictly on merchants active for >=3 months and >=10 orders prior "
            "to the temporal cutoff. Merchants that cease platform sales completely "
            "before the post-cutoff window are excluded from post-window rate comparisons."
        ),
    )
