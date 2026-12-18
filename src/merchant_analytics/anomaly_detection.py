"""Merchant Anomaly Detection Engine and Investigation Workflow."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKFLOW_DB = PROJECT_ROOT / "data" / "processed" / "anomaly_workflow.db"

VALID_INVESTIGATION_STATUSES: Tuple[str, ...] = (
    "New",
    "Under Review",
    "Resolved",
    "False Positive",
)


def _severity_from_z(abs_z: float) -> str:
    if abs_z >= 4.0:
        return "Critical"
    if abs_z >= 3.0:
        return "High"
    return "Medium"


def detect_merchant_anomalies(
    monthly_trends_df: pd.DataFrame,
    scorecard_df: Optional[pd.DataFrame] = None,
    min_history_months: int = 4,
    z_threshold: float = 2.5,
    iqr_multiplier: float = 1.5,
    min_monthly_orders: int = 5,
) -> pd.DataFrame:
    """Detect statistically grounded operational anomalies in merchant time series.

    Combines rolling/historical Z-score + IQR fences for monthly order volume,
    monthly revenue, cancellation rate spikes, delivery delay spikes, and review
    score drops, plus cross-sectional customer/category concentration alerts.

    Never labels any anomaly as confirmed fraud.
    """
    if monthly_trends_df is None or monthly_trends_df.empty:
        return pd.DataFrame(
            columns=[
                "anomaly_id",
                "seller_id",
                "detection_period",
                "anomaly_type",
                "observed_value",
                "historical_baseline",
                "deviation",
                "z_score",
                "severity",
                "detection_method",
                "explanation",
                "recommended_action",
                "investigation_status",
            ]
        )

    df = monthly_trends_df.copy()
    df["order_month"] = pd.to_datetime(df["order_month"], errors="coerce")
    df = df.dropna(subset=["seller_id", "order_month"]).sort_values(
        ["seller_id", "order_month"]
    )

    records: List[Dict[str, object]] = []

    metric_specs = [
        (
            "monthly_orders",
            "Order Volume Spike/Drop",
            "orders",
            "both",
            "Verify inventory/fulfillment capacity and inspect order source mix for sudden volume shifts.",
        ),
        (
            "monthly_product_revenue",
            "Revenue Anomaly",
            "R$",
            "both",
            "Review SKU pricing mix, high-ticket items, and fulfillment readiness for revenue shift.",
        ),
        (
            "monthly_cancellation_rate",
            "Cancellation Rate Spike",
            "rate",
            "high",
            "Audit out-of-stock SKUs, seller dispatch delays, and listing accuracy.",
        ),
        (
            "monthly_delay_rate",
            "Delivery Delay Spike",
            "rate",
            "high",
            "Review carrier handoff SLA, warehouse backlog, and regional shipping bottlenecks.",
        ),
        (
            "monthly_avg_review_score",
            "Review Score Drop",
            "stars",
            "low",
            "Inspect recent 1-2 star customer comments for product quality or shipping damage.",
        ),
    ]

    for seller_id, grp in df.groupby("seller_id"):
        grp = grp.sort_values("order_month").reset_index(drop=True)
        if len(grp) < min_history_months:
            continue

        # Only evaluate merchants with meaningful operational volume
        if grp["monthly_orders"].sum() < min_monthly_orders * 2:
            continue

        for col, anomaly_type, unit, direction, action in metric_specs:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce")
            if vals.notna().sum() < min_history_months:
                continue

            for idx in range(min_history_months - 1, len(grp)):
                if int(grp.loc[idx, "monthly_orders"]) < min_monthly_orders:
                    continue
                current_val = vals.iloc[idx]
                if pd.isna(current_val):
                    continue

                # Strictly use prior months (no future leakage) for baseline
                prior_vals = vals.iloc[:idx].dropna()
                if len(prior_vals) < 3:
                    continue

                baseline_mean = float(prior_vals.mean())
                baseline_std = float(prior_vals.std(ddof=1))
                q1, q3 = np.percentile(prior_vals.values, [25, 75])
                iqr = float(q3 - q1)
                upper_fence = q3 + iqr_multiplier * iqr
                lower_fence = q1 - iqr_multiplier * iqr

                # Guard against near-zero std when prior months were constant
                if baseline_std < 1e-6:
                    if abs(float(current_val) - baseline_mean) < 1e-6:
                        continue
                    # Require meaningful absolute shift if prior std is 0
                    if unit == "rate" and abs(float(current_val) - baseline_mean) < 0.15:
                        continue
                    if unit == "stars" and abs(float(current_val) - baseline_mean) < 1.0:
                        continue
                    z_val = 3.5 if float(current_val) > baseline_mean else -3.5
                else:
                    z_val = (float(current_val) - baseline_mean) / baseline_std

                is_high_outlier = (z_val >= z_threshold) and (
                    float(current_val) > upper_fence or iqr == 0
                )
                is_low_outlier = (z_val <= -z_threshold) and (
                    float(current_val) < lower_fence or iqr == 0
                )

                triggered = False
                if direction == "high" and is_high_outlier:
                    triggered = True
                elif direction == "low" and is_low_outlier:
                    triggered = True
                elif direction == "both" and (is_high_outlier or is_low_outlier):
                    triggered = True

                # Practical materiality filters to prevent noisy low-magnitude alerts
                if triggered and unit == "rate" and float(current_val) < 0.15:
                    triggered = False
                if triggered and unit == "stars" and float(current_val) > 3.2:
                    triggered = False

                if not triggered:
                    continue

                period_str = grp.loc[idx, "order_month"].strftime("%Y-%m")
                deviation = float(current_val) - baseline_mean
                abs_z = abs(float(z_val))
                severity = _severity_from_z(abs_z)
                anomaly_id = f"{seller_id[:10]}_{period_str}_{col}"

                if unit == "R$":
                    obs_txt = f"R${float(current_val):,.2f}"
                    base_txt = f"R${baseline_mean:,.2f}"
                    dev_txt = f"{deviation:+,.2f} R$"
                elif unit == "rate":
                    obs_txt = f"{float(current_val) * 100:.1f}%"
                    base_txt = f"{baseline_mean * 100:.1f}%"
                    dev_txt = f"{deviation * 100:+.1f} pp"
                else:
                    obs_txt = f"{float(current_val):.2f}"
                    base_txt = f"{baseline_mean:.2f}"
                    dev_txt = f"{deviation:+.2f}"

                records.append(
                    {
                        "anomaly_id": anomaly_id,
                        "seller_id": seller_id,
                        "detection_period": period_str,
                        "anomaly_type": anomaly_type,
                        "observed_value": round(float(current_val), 4),
                        "historical_baseline": round(baseline_mean, 4),
                        "deviation": round(deviation, 4),
                        "z_score": round(float(z_val), 2),
                        "severity": severity,
                        "detection_method": "Prior-Window Z-Score + IQR Fence",
                        "explanation": (
                            f"{anomaly_type} in {period_str}: observed {obs_txt} vs "
                            f"prior baseline {base_txt} ({dev_txt}, z={z_val:+.2f}). "
                            "Operational indicator only, not confirmed fraud."
                        ),
                        "recommended_action": action,
                        "investigation_status": "New",
                    }
                )

    # Cross-sectional customer concentration anomaly check (merchants with >=10 orders)
    if scorecard_df is not None and not scorecard_df.empty:
        conc = scorecard_df[
            (scorecard_df["total_orders"] >= 10)
            & (scorecard_df["top_customer_revenue_share"] >= 0.45)
        ]
        for _, row in conc.iterrows():
            share = float(row["top_customer_revenue_share"])
            seller_id = str(row["seller_id"])
            records.append(
                {
                    "anomaly_id": f"{seller_id[:10]}_cross_concentration",
                    "seller_id": seller_id,
                    "detection_period": "Cumulative",
                    "anomaly_type": "Customer Revenue Concentration",
                    "observed_value": round(share, 4),
                    "historical_baseline": 0.15,
                    "deviation": round(share - 0.15, 4),
                    "z_score": round((share - 0.15) / 0.10, 2),
                    "severity": "High" if share >= 0.65 else "Medium",
                    "detection_method": "Concentration Threshold",
                    "explanation": (
                        f"Single customer accounts for {share * 100:.1f}% of merchant "
                        f"revenue across {int(row['total_orders'])} orders. "
                        "Operational indicator only, not confirmed fraud."
                    ),
                    "recommended_action": (
                        "Review buyer concentration and order cadence to assess retention dependency."
                    ),
                    "investigation_status": "New",
                }
            )

    anomalies_df = pd.DataFrame(records)
    if not anomalies_df.empty:
        sev_order = {"Critical": 0, "High": 1, "Medium": 2}
        anomalies_df["_sev_rank"] = anomalies_df["severity"].map(sev_order).fillna(3)
        anomalies_df = (
            anomalies_df.sort_values(["_sev_rank", "z_score"], ascending=[True, False])
            .drop(columns=["_sev_rank"])
            .drop_duplicates(subset=["anomaly_id"])
            .reset_index(drop=True)
        )
    return anomalies_df


class AnomalyWorkflowStore:
    """SQLite-backed investigation status & audit trail store for anomalies."""

    def __init__(self, db_path: Path | str = DEFAULT_WORKFLOW_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anomaly_status (
                    anomaly_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    notes TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anomaly_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anomaly_id TEXT NOT NULL,
                    previous_status TEXT,
                    new_status TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    notes TEXT,
                    changed_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def update_status(
        self,
        anomaly_id: str,
        new_status: str,
        actor: str,
        notes: str = "",
    ) -> None:
        """Update investigation status and append an immutable audit log record."""
        if new_status not in VALID_INVESTIGATION_STATUSES:
            raise ValueError(
                f"Invalid status '{new_status}'. "
                f"Valid statuses: {VALID_INVESTIGATION_STATUSES}"
            )
        if not anomaly_id or not str(anomaly_id).strip():
            raise ValueError("anomaly_id must be non-empty.")

        now = datetime.now(timezone.utc).isoformat()
        clean_actor = str(actor or "analyst").strip()[:64]
        clean_notes = str(notes or "").strip()[:500]

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT status FROM anomaly_status WHERE anomaly_id = ?",
                (anomaly_id,),
            )
            row = cur.fetchone()
            prev_status = row[0] if row else "New"

            conn.execute(
                """
                INSERT INTO anomaly_status (anomaly_id, status, updated_by, notes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(anomaly_id) DO UPDATE SET
                    status = excluded.status,
                    updated_by = excluded.updated_by,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (anomaly_id, new_status, clean_actor, clean_notes, now),
            )
            conn.execute(
                """
                INSERT INTO anomaly_audit_log (
                    anomaly_id, previous_status, new_status, changed_by, notes, changed_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (anomaly_id, prev_status, new_status, clean_actor, clean_notes, now),
            )
            conn.commit()

    def apply_statuses(self, anomalies_df: pd.DataFrame) -> pd.DataFrame:
        """Overlay persisted investigation statuses onto detected anomalies."""
        if anomalies_df.empty:
            return anomalies_df
        with self._connect() as conn:
            status_df = pd.read_sql_query(
                "SELECT anomaly_id, status AS saved_status FROM anomaly_status", conn
            )
        if status_df.empty:
            return anomalies_df
        merged = anomalies_df.merge(status_df, on="anomaly_id", how="left")
        merged["investigation_status"] = merged["saved_status"].fillna(
            merged["investigation_status"]
        )
        return merged.drop(columns=["saved_status"])

    def get_audit_log(self, limit: int = 100) -> pd.DataFrame:
        """Return recent anomaly investigation audit events."""
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT anomaly_id, previous_status, new_status, changed_by, notes, changed_at
                FROM anomaly_audit_log
                ORDER BY id DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )
