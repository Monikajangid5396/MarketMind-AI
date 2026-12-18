"""Reproducible pipeline script for Merchant Analytics, Risk, Anomalies, and Governance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.governance import check_artifact_freshness, run_data_quality_checks
from src.merchant_analytics import (
    build_merchant_analytics,
    detect_merchant_anomalies,
    evaluate_delivery_delay_prediction,
    evaluate_merchant_deterioration_prediction,
    score_merchants,
)
from src.merchant_analytics.features import _load_raw_tables
from src.recommendations import generate_merchant_recommendations


def run_pipeline() -> dict:
    reports_dir = PROJECT_ROOT / "reports" / "analysis"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("1. Building merchant feature scorecards & monthly trends...")
    bundle = build_merchant_analytics(save_outputs=True, output_dir=reports_dir)
    print("   Reconciliation:", json.dumps(bundle.reconciliation))

    print("2. Scoring merchant operational risk...")
    scored_df, risk_summary = score_merchants(bundle.scorecard)
    scored_df.to_csv(reports_dir / "merchant_risk_scores.csv", index=False)
    print("   Risk tiers:", json.dumps(risk_summary["tier_distribution"]))

    print("3. Running merchant anomaly detection...")
    anomalies_df = detect_merchant_anomalies(
        bundle.monthly_trends, scorecard_df=bundle.scorecard
    )
    anomalies_df.to_csv(reports_dir / "merchant_anomalies.csv", index=False)
    print(f"   Anomalies detected: {len(anomalies_df)}")

    print("4. Generating evidence-backed recommendations...")
    recs_df = generate_merchant_recommendations(scored_df, anomalies_df=anomalies_df)
    recs_df.to_csv(reports_dir / "merchant_recommendations.csv", index=False)
    print(f"   Recommendations generated: {len(recs_df)}")

    print("5. Evaluating chronological predictive models...")
    raw_tables = _load_raw_tables()
    delay_report = evaluate_delivery_delay_prediction(
        orders=raw_tables["orders"],
        order_items=raw_tables["order_items"],
        products=raw_tables["products"],
        sellers=raw_tables["sellers"],
        customers=raw_tables["customers"],
    )
    det_report = evaluate_merchant_deterioration_prediction(bundle.monthly_trends)

    delay_report.metrics_table.to_csv(
        reports_dir / "delivery_delay_prediction_metrics.csv", index=False
    )
    delay_report.feature_importance.to_csv(
        reports_dir / "delivery_delay_feature_importance.csv", index=False
    )
    det_report.metrics_table.to_csv(
        reports_dir / "merchant_deterioration_metrics.csv", index=False
    )
    det_report.feature_importance.to_csv(
        reports_dir / "merchant_deterioration_feature_importance.csv", index=False
    )

    print("6. Running data quality & freshness checks...")
    dq_df = run_data_quality_checks(bundle.scorecard, bundle.reconciliation)
    dq_df.to_csv(reports_dir / "data_quality_checks.csv", index=False)
    freshness_df = check_artifact_freshness()
    freshness_df.to_csv(reports_dir / "artifact_freshness.csv", index=False)

    summary = {
        "reconciliation": bundle.reconciliation,
        "risk_summary": risk_summary,
        "anomalies_detected": int(len(anomalies_df)),
        "recommendations_generated": int(len(recs_df)),
        "delivery_delay_eval": {
            "cutoff_date": delay_report.cutoff_date,
            "train_rows": delay_report.train_rows,
            "test_rows": delay_report.test_rows,
            "positive_rate_test_pct": delay_report.positive_rate_test,
            "metrics": delay_report.metrics_table.to_dict(orient="records"),
        },
        "deterioration_eval": {
            "cutoff_date": det_report.cutoff_date,
            "train_rows": det_report.train_rows,
            "test_rows": det_report.test_rows,
            "positive_rate_test_pct": det_report.positive_rate_test,
            "metrics": det_report.metrics_table.to_dict(orient="records"),
        },
        "data_quality": dq_df.to_dict(orient="records"),
    }
    (reports_dir / "merchant_pipeline_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print("Pipeline completed successfully!")
    return summary


if __name__ == "__main__":
    run_pipeline()
