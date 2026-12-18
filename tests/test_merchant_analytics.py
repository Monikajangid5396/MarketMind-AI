"""Comprehensive unit tests for merchant analytics, risk scoring, anomalies, recommendations, and governance."""

from __future__ import annotations

import pandas as pd
import pytest

from src.governance import run_data_quality_checks
from src.merchant_analytics import (
    AnomalyWorkflowStore,
    build_merchant_analytics_from_frames,
    detect_merchant_anomalies,
    evaluate_merchant_deterioration_prediction,
    score_merchants,
)
from src.recommendations import generate_merchant_recommendations


def _build_synthetic_olist_frames() -> dict[str, pd.DataFrame]:
    sellers = pd.DataFrame(
        {
            "seller_id": ["s_good", "s_risky", "s_tiny"],
            "seller_zip_code_prefix": ["01000", "20000", "30000"],
            "seller_city": ["sao paulo", "rio de janeiro", "belo horizonte"],
            "seller_state": ["SP", "RJ", "MG"],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": ["p1", "p2", "p3"],
            "product_category_name": ["beleza_saude", "eletronicos", "casa_conforto"],
        }
    )
    translation = pd.DataFrame(
        {
            "product_category_name": ["beleza_saude", "eletronicos", "casa_conforto"],
            "product_category_name_english": ["health_beauty", "electronics", "home_comfort"],
        }
    )
    customers = pd.DataFrame(
        {
            "customer_id": [f"c_{i}" for i in range(1, 29)],
            "customer_unique_id": [
                # s_good has diverse buyers; s_risky has concentrated buyer cu_conc
                *(f"cu_good_{i}" for i in range(1, 13)),
                *("cu_conc" for _ in range(10)),
                "cu_r_other1",
                "cu_r_other2",
                "cu_r_other3",
                "cu_r_other4",
                "cu_tiny_1",
                "cu_tiny_2",
            ],
            "customer_state": ["SP"] * 28,
        }
    )

    order_rows = []
    item_rows = []
    payment_rows = []
    review_rows = []

    # s_good: 12 delivered on-time orders across 4 months (Jan-Apr 2018)
    for i in range(1, 13):
        oid = f"o_good_{i}"
        month = (i - 1) // 3 + 1
        purchase = f"2018-0{month}-05 10:00:00"
        est = f"2018-0{month}-15 00:00:00"
        deliv = f"2018-0{month}-12 12:00:00"
        order_rows.append(
            {
                "order_id": oid,
                "customer_id": f"c_{i}",
                "order_status": "delivered",
                "order_purchase_timestamp": purchase,
                "order_delivered_customer_date": deliv,
                "order_estimated_delivery_date": est,
            }
        )
        # Split payment into 2 sequential rows to verify zero join duplication
        payment_rows.append({"order_id": oid, "payment_sequential": 1, "payment_value": 60.0})
        payment_rows.append({"order_id": oid, "payment_sequential": 2, "payment_value": 50.0})
        item_rows.append(
            {
                "order_id": oid,
                "order_item_id": 1,
                "product_id": "p1" if i % 2 == 0 else "p2",
                "seller_id": "s_good",
                "price": 100.0,
                "freight_value": 10.0,
            }
        )
        review_rows.append({"order_id": oid, "review_score": 5})

    # s_risky: 14 orders across 5 months, late + cancelled + 1-star reviews + spike in month 5
    for idx, i in enumerate(range(13, 27)):
        oid = f"o_risky_{i}"
        month = 1 + (idx // 2 if idx < 8 else 4)  # months 1..4 (2 orders each), month 5 (6 orders!)
        purchase = f"2018-0{month}-05 10:00:00"
        est = f"2018-0{month}-10 00:00:00"
        is_cancel = idx in (0, 2, 4, 8, 9)
        deliv = None if is_cancel else f"2018-0{month}-20 12:00:00"
        order_rows.append(
            {
                "order_id": oid,
                "customer_id": f"c_{i}",
                "order_status": "canceled" if is_cancel else "delivered",
                "order_purchase_timestamp": purchase,
                "order_delivered_customer_date": deliv,
                "order_estimated_delivery_date": est,
            }
        )
        payment_rows.append({"order_id": oid, "payment_sequential": 1, "payment_value": 220.0})
        item_rows.append(
            {
                "order_id": oid,
                "order_item_id": 1,
                "product_id": "p3",
                "seller_id": "s_risky",
                "price": 200.0,
                "freight_value": 20.0,
            }
        )
        review_rows.append({"order_id": oid, "review_score": 1})

    # s_tiny: only 2 orders (should be protected from High/Critical risk!)
    for idx, i in enumerate(range(27, 29)):
        oid = f"o_tiny_{i}"
        order_rows.append(
            {
                "order_id": oid,
                "customer_id": f"c_{i}",
                "order_status": "canceled",
                "order_purchase_timestamp": "2018-04-05 10:00:00",
                "order_delivered_customer_date": None,
                "order_estimated_delivery_date": "2018-04-12 00:00:00",
            }
        )
        payment_rows.append({"order_id": oid, "payment_sequential": 1, "payment_value": 55.0})
        item_rows.append(
            {
                "order_id": oid,
                "order_item_id": 1,
                "product_id": "p3",
                "seller_id": "s_tiny",
                "price": 50.0,
                "freight_value": 5.0,
            }
        )
        review_rows.append({"order_id": oid, "review_score": 1})

    return {
        "orders": pd.DataFrame(order_rows),
        "order_items": pd.DataFrame(item_rows),
        "payments": pd.DataFrame(payment_rows),
        "reviews": pd.DataFrame(review_rows),
        "products": products,
        "sellers": sellers,
        "customers": customers,
        "category_translation": translation,
    }


def test_merchant_features_prevent_join_duplication_and_reconcile() -> None:
    frames = _build_synthetic_olist_frames()
    bundle = build_merchant_analytics_from_frames(**frames, save_outputs=False)

    assert bundle.reconciliation["product_revenue_diff"] == pytest.approx(0.0, abs=1e-4)
    assert bundle.reconciliation["freight_value_diff"] == pytest.approx(0.0, abs=1e-4)

    s_good = bundle.scorecard[bundle.scorecard["seller_id"] == "s_good"].iloc[0]
    assert s_good["total_orders"] == 12
    # 12 * 100 = 1200 even though payments had 2 rows per order!
    assert s_good["total_product_revenue"] == pytest.approx(1200.0)
    assert s_good["total_allocated_payment"] == pytest.approx(1320.0)
    assert s_good["cancellation_rate"] == pytest.approx(0.0)

    dq = run_data_quality_checks(bundle.scorecard, bundle.reconciliation)
    assert (dq[dq["check_name"] != "Dedicated Read-Only DB Role Configured"]["status"] == "PASS").all()


def test_risk_scoring_explains_drivers_and_protects_small_merchants() -> None:
    frames = _build_synthetic_olist_frames()
    bundle = build_merchant_analytics_from_frames(**frames, save_outputs=False)
    scored, summary = score_merchants(bundle.scorecard)

    tiny_row = scored[scored["seller_id"] == "s_tiny"].iloc[0]
    assert tiny_row["risk_tier"] == "Insufficient Data"
    assert pd.isna(tiny_row["operational_risk_score"])

    good_row = scored[scored["seller_id"] == "s_good"].iloc[0]
    risky_row = scored[scored["seller_id"] == "s_risky"].iloc[0]

    assert risky_row["operational_risk_score"] > good_row["operational_risk_score"]
    assert risky_row["risk_tier"] in ("High", "Critical")
    assert "Primary driver:" in risky_row["risk_explanation"]
    assert "Olist has no verified fraud/AML labels" in summary["disclaimer"]


def test_anomaly_detection_and_workflow_audit_trail(tmp_path) -> None:
    frames = _build_synthetic_olist_frames()
    bundle = build_merchant_analytics_from_frames(**frames, save_outputs=False)
    anomalies = detect_merchant_anomalies(
        bundle.monthly_trends,
        scorecard_df=bundle.scorecard,
        min_history_months=4,
        z_threshold=2.0,
        min_monthly_orders=2,
    )
    assert not anomalies.empty
    assert (anomalies["seller_id"] == "s_risky").any()
    assert anomalies["explanation"].str.contains("not confirmed fraud").all()

    store = AnomalyWorkflowStore(db_path=tmp_path / "anom.db")
    target_id = str(anomalies.iloc[0]["anomaly_id"])
    store.update_status(target_id, "Under Review", actor="analyst_1", notes="Checking SLA logs")
    store.update_status(target_id, "Resolved", actor="analyst_1", notes="Confirmed carrier delay")

    updated = store.apply_statuses(anomalies)
    assert updated.loc[updated["anomaly_id"] == target_id, "investigation_status"].iloc[0] == "Resolved"
    audit = store.get_audit_log()
    assert len(audit) == 2
    assert audit.iloc[0]["new_status"] == "Resolved"
    assert audit.iloc[0]["previous_status"] == "Under Review"


def test_recommendations_are_evidence_backed() -> None:
    frames = _build_synthetic_olist_frames()
    bundle = build_merchant_analytics_from_frames(**frames, save_outputs=False)
    scored, _ = score_merchants(bundle.scorecard)
    anomalies = detect_merchant_anomalies(
        bundle.monthly_trends, scorecard_df=bundle.scorecard, min_history_months=4, min_monthly_orders=2
    )
    recs = generate_merchant_recommendations(scored, anomalies_df=anomalies, min_orders=10)
    assert not recs.empty
    assert (recs["seller_id"] == "s_risky").any()
    assert recs["supporting_metric"].str.len().gt(10).all()
    assert recs["suggested_action"].str.len().gt(10).all()
