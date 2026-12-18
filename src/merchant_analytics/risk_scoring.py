"""Explainable Merchant Operational Risk Scoring Engine.

IMPORTANT DISCLAIMER:
This module computes an operational risk indicator score from Olist marketplace
seller fulfillment, cancellation, review, concentration, and stability metrics.
The Olist dataset does not contain confirmed financial crime, AML, or fraud
labels; scores must never be presented as confirmed fraud or AML detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


DEFAULT_RISK_WEIGHTS: Dict[str, float] = {
    "cancellation_rate": 0.25,
    "delivery_delay_rate": 0.22,
    "low_review_rate": 0.20,
    "revenue_instability": 0.13,
    "concentration_risk": 0.10,
    "performance_deterioration": 0.10,
}

DEFAULT_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "cancellation_rate": {"warn": 0.03, "critical": 0.10},       # 3% warn, 10% critical
    "delivery_delay_rate": {"warn": 0.10, "critical": 0.25},     # 10% warn, 25% critical
    "low_review_rate": {"warn": 0.15, "critical": 0.35},         # 15% <=2-star warn, 35% critical
    "revenue_instability": {"warn": 0.75, "critical": 1.50},     # Monthly revenue CV
    "concentration_risk": {"warn": 0.75, "critical": 0.95},      # Category HHI / top customer share
    "performance_deterioration": {"warn": -15.0, "critical": -40.0},  # Revenue growth % drop
}

MIN_ORDERS_FOR_HIGH_RISK = 10
MIN_ORDERS_FOR_SCORING = 3


@dataclass(frozen=True)
class RiskScoringConfig:
    """Configurable weights, thresholds, and minimum-observation safeguards."""

    weights: Dict[str, float]
    thresholds: Dict[str, Dict[str, float]]
    min_orders_for_scoring: int = MIN_ORDERS_FOR_SCORING
    min_orders_for_high_risk: int = MIN_ORDERS_FOR_HIGH_RISK
    enable_isolation_forest: bool = True
    isolation_contamination: float = 0.05
    random_state: int = 42


def _normalize_upper_bounded(value: float, cap: float) -> float:
    """Normalize non-negative indicator to [0, 1] with smooth linear cap."""
    if not np.isfinite(value) or cap <= 0:
        return 0.0
    return float(np.clip(value / cap, 0.0, 1.0))


def _normalize_deterioration(growth_pct: float, max_drop_pct: float = 60.0) -> float:
    """Convert negative revenue growth (%) into a [0, 1] deterioration risk score."""
    if not np.isfinite(growth_pct) or growth_pct >= 0:
        return 0.0
    return float(np.clip(abs(growth_pct) / max_drop_pct, 0.0, 1.0))


def assign_risk_tier(score: float, total_orders: int, min_orders_high: int) -> str:
    """Assign Low/Moderate/High/Critical tier with small-sample protection."""
    if total_orders < MIN_ORDERS_FOR_SCORING:
        return "Insufficient Data"
    # Prevent small merchants from automatically receiving High/Critical scores
    if total_orders < min_orders_high:
        return "Moderate" if score >= 45.0 else "Low"
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 25.0:
        return "Moderate"
    return "Low"


def score_merchants(
    scorecard_df: pd.DataFrame,
    config: Optional[RiskScoringConfig] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Calculate explainable merchant operational risk scores (0–100) and drivers.

    Returns:
        Tuple of (scored DataFrame with per-feature contributions & explanations,
                  methodology/stability summary dict).
    """
    if scorecard_df is None or scorecard_df.empty:
        raise ValueError("Merchant scorecard DataFrame is empty.")

    cfg = config or RiskScoringConfig(
        weights=dict(DEFAULT_RISK_WEIGHTS),
        thresholds=dict(DEFAULT_THRESHOLDS),
    )

    weight_sum = sum(cfg.weights.values())
    if weight_sum <= 0:
        raise ValueError("Risk weights must sum to a positive value.")
    norm_weights = {k: v / weight_sum for k, v in cfg.weights.items()}

    df = scorecard_df.copy()

    # Safe defaults for optional columns
    for col, default in (
        ("total_orders", 0),
        ("cancellation_rate", 0.0),
        ("delivery_delay_rate", 0.0),
        ("low_review_rate", 0.0),
        ("revenue_cv", 0.0),
        ("category_hhi", 0.0),
        ("top_customer_revenue_share", 0.0),
        ("revenue_growth_pct", 0.0),
    ):
        if col not in df.columns:
            df[col] = default

    # Normalized indicator sub-scores in [0, 1]
    df["ind_cancellation"] = df["cancellation_rate"].apply(
        lambda v: _normalize_upper_bounded(float(v) if pd.notna(v) else 0.0, 0.15)
    )
    df["ind_delivery_delay"] = df["delivery_delay_rate"].apply(
        lambda v: _normalize_upper_bounded(float(v) if pd.notna(v) else 0.0, 0.35)
    )
    df["ind_low_review"] = df["low_review_rate"].apply(
        lambda v: _normalize_upper_bounded(float(v) if pd.notna(v) else 0.0, 0.45)
    )
    df["ind_instability"] = df["revenue_cv"].apply(
        lambda v: _normalize_upper_bounded(float(v) if pd.notna(v) else 0.0, 2.0)
    )
    df["ind_concentration"] = np.maximum(
        df["category_hhi"].fillna(0.0).astype(float),
        df["top_customer_revenue_share"].fillna(0.0).astype(float),
    ).clip(0.0, 1.0)
    df["ind_deterioration"] = df["revenue_growth_pct"].apply(
        lambda v: _normalize_deterioration(float(v) if pd.notna(v) else 0.0, 60.0)
    )

    # Weighted point contributions (sum to 0–100)
    df["contrib_cancellation"] = (
        df["ind_cancellation"] * norm_weights["cancellation_rate"] * 100.0
    ).round(2)
    df["contrib_delivery_delay"] = (
        df["ind_delivery_delay"] * norm_weights["delivery_delay_rate"] * 100.0
    ).round(2)
    df["contrib_low_review"] = (
        df["ind_low_review"] * norm_weights["low_review_rate"] * 100.0
    ).round(2)
    df["contrib_instability"] = (
        df["ind_instability"] * norm_weights["revenue_instability"] * 100.0
    ).round(2)
    df["contrib_concentration"] = (
        df["ind_concentration"] * norm_weights["concentration_risk"] * 100.0
    ).round(2)
    df["contrib_deterioration"] = (
        df["ind_deterioration"] * norm_weights["performance_deterioration"] * 100.0
    ).round(2)

    raw_score = (
        df["contrib_cancellation"]
        + df["contrib_delivery_delay"]
        + df["contrib_low_review"]
        + df["contrib_instability"]
        + df["contrib_concentration"]
        + df["contrib_deterioration"]
    )

    # Bayesian shrinkage / sample-size dampening for small merchants (< min_orders_for_high_risk)
    # Prevents 1-order merchants with 1 late shipment from jumping to score 100.
    orders_arr = df["total_orders"].fillna(0).astype(float)
    credibility_factor = np.clip(
        orders_arr / float(max(cfg.min_orders_for_high_risk, 1)), 0.25, 1.0
    )
    df["credibility_factor"] = credibility_factor.round(2)
    df["operational_risk_score"] = np.where(
        orders_arr < cfg.min_orders_for_scoring,
        np.nan,
        (raw_score * credibility_factor).round(2),
    )

    df["risk_tier"] = [
        assign_risk_tier(
            float(s) if pd.notna(s) else 0.0,
            int(o),
            cfg.min_orders_for_high_risk,
        )
        for s, o in zip(df["operational_risk_score"], orders_arr)
    ]

    # Secondary unsupervised Isolation Forest check on eligible merchants
    df["isolation_forest_outlier"] = False
    df["isolation_anomaly_score"] = np.nan
    eligible_mask = orders_arr >= cfg.min_orders_for_high_risk
    feature_cols = [
        "ind_cancellation",
        "ind_delivery_delay",
        "ind_low_review",
        "ind_instability",
        "ind_concentration",
        "ind_deterioration",
    ]
    if cfg.enable_isolation_forest and eligible_mask.sum() >= 20:
        x_mat = df.loc[eligible_mask, feature_cols].fillna(0.0).values
        scaler = RobustScaler()
        x_scaled = scaler.fit_transform(x_mat)
        iso = IsolationForest(
            contamination=cfg.isolation_contamination,
            random_state=cfg.random_state,
            n_estimators=100,
        )
        preds = iso.fit_predict(x_scaled)
        scores = -iso.decision_function(x_scaled)
        df.loc[eligible_mask, "isolation_forest_outlier"] = preds == -1
        df.loc[eligible_mask, "isolation_anomaly_score"] = np.round(scores, 4)

    # Human-readable driver explanations
    contrib_map = {
        "contrib_cancellation": "Cancellation rate",
        "contrib_delivery_delay": "Delivery delay rate",
        "contrib_low_review": "Low review rate (<=2 stars)",
        "contrib_instability": "Monthly revenue volatility",
        "contrib_concentration": "Category/customer concentration",
        "contrib_deterioration": "Recent revenue contraction",
    }

    explanations: List[str] = []
    primary_drivers: List[str] = []
    for _, row in df.iterrows():
        n_orders = int(row["total_orders"])
        if n_orders < cfg.min_orders_for_scoring:
            primary_drivers.append("Insufficient Observations")
            explanations.append(
                f"Insufficient history ({n_orders} orders < minimum {cfg.min_orders_for_scoring}). "
                "Excluded from High/Critical classification."
            )
            continue

        contribs = {
            label: float(row[col]) for col, label in contrib_map.items()
        }
        sorted_drivers = sorted(contribs.items(), key=lambda x: x[1], reverse=True)
        top_label, top_pts = sorted_drivers[0]
        second_label, second_pts = sorted_drivers[1]
        primary_drivers.append(top_label)

        note_parts = [
            f"Primary driver: {top_label} (+{top_pts:.1f} pts)",
            f"Secondary: {second_label} (+{second_pts:.1f} pts)",
        ]
        if n_orders < cfg.min_orders_for_high_risk:
            note_parts.append(
                f"Small-merchant safeguard active ({n_orders} orders < {cfg.min_orders_for_high_risk}; "
                f"credibility factor {row['credibility_factor']:.2f})"
            )
        if bool(row["isolation_forest_outlier"]):
            note_parts.append("Flagged as multivariate outlier by Isolation Forest")
        explanations.append(" | ".join(note_parts))

    df["primary_risk_driver"] = primary_drivers
    df["risk_explanation"] = explanations

    df = df.sort_values(
        ["operational_risk_score", "total_orders"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)

    # Stability & tier summary
    tier_counts = df["risk_tier"].value_counts().to_dict()
    scored_valid = df.dropna(subset=["operational_risk_score"])
    iso_overlap = 0.0
    high_or_crit = scored_valid["risk_tier"].isin(["High", "Critical"])
    if high_or_crit.any():
        iso_overlap = float(
            scored_valid.loc[high_or_crit, "isolation_forest_outlier"].mean() * 100.0
        )

    summary = {
        "total_merchants": int(len(df)),
        "scored_merchants": int(len(scored_valid)),
        "insufficient_data_merchants": int(tier_counts.get("Insufficient Data", 0)),
        "tier_distribution": tier_counts,
        "mean_risk_score": round(float(scored_valid["operational_risk_score"].mean()), 2)
        if not scored_valid.empty
        else 0.0,
        "median_risk_score": round(float(scored_valid["operational_risk_score"].median()), 2)
        if not scored_valid.empty
        else 0.0,
        "isolation_forest_outliers": int(df["isolation_forest_outlier"].sum()),
        "high_risk_isolation_agreement_pct": round(iso_overlap, 2),
        "weights": norm_weights,
        "disclaimer": (
            "Operational risk indicators reflect fulfillment, cancellation, review, "
            "and concentration patterns only; Olist has no verified fraud/AML labels."
        ),
    }

    return df, summary
