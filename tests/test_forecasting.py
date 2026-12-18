"""Unit and integration tests for Phase 1 automated forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    SUPPORTED_HORIZONS,
    SUPPORTED_MODELS,
    fit_and_forecast,
    generate_future_forecast,
    load_and_validate_sales_data,
    run_expanding_window_cv,
    select_best_model,
    summarize_cv_results,
    validate_sales_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MONTHLY_SALES_CSV = PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"
CV_CSV = PROJECT_ROOT / "data" / "processed" / "forecast_cross_validation.csv"


def _make_sample_sales(n_months: int = 24, slope: float = 5000.0) -> pd.DataFrame:
    months = pd.date_range("2017-01-01", periods=n_months, freq="MS")
    revenues = [100_000.0 + i * slope for i in range(n_months)]
    return pd.DataFrame(
        {
            "month": months,
            "total_orders": [100 + i * 5 for i in range(n_months)],
            "monthly_revenue": revenues,
        }
    )


def test_validate_sales_dataframe_handles_missing_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "month": ["2018-01-15", "2018-01-20", "2018-02-01", "2018-03-01", "bad-date"],
            "monthly_revenue": [100.0, 50.0, 200.0, 300.0, 999.0],
        }
    )
    cleaned, summary = validate_sales_dataframe(df, min_months=3)
    assert len(cleaned) == 3
    assert summary.dropped_rows == 1
    assert summary.duplicate_months_aggregated == 1
    assert cleaned.loc[0, "monthly_revenue"] == pytest.approx(150.0)


def test_validate_sales_dataframe_rejects_negative_and_short_series() -> None:
    short_df = _make_sample_sales(n_months=2)
    with pytest.raises(ValueError, match="At least 3 valid months"):
        validate_sales_dataframe(short_df, min_months=3)

    neg_df = _make_sample_sales(n_months=5)
    neg_df.loc[2, "monthly_revenue"] = -10.0
    with pytest.raises(ValueError, match="negative revenue"):
        validate_sales_dataframe(neg_df, min_months=3)


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("horizon", SUPPORTED_HORIZONS)
def test_all_models_forecast_expected_horizon_and_non_negative(
    model_name: str, horizon: int
) -> None:
    series = _make_sample_sales(n_months=24)["monthly_revenue"].values
    preds = fit_and_forecast(model_name, series, horizon=horizon, moving_avg_window=3)
    assert preds.shape == (horizon,)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all()


def test_select_best_model_dynamically_by_mae_and_rmse() -> None:
    # Model A wins on MAE, Model B wins on RMSE
    cv_summary = pd.DataFrame(
        {
            "Model": ["Moving Average", "Holt Damped Trend", "Naive Baseline"],
            "MAE": [100.0, 105.0, 150.0],
            "RMSE": [140.0, 120.0, 180.0],
            "Validation_Folds": [12, 12, 12],
        }
    )
    best_mae_name, best_mae_val, _ = select_best_model(cv_summary, metric="MAE")
    best_rmse_name, best_rmse_val, _ = select_best_model(cv_summary, metric="RMSE")

    assert best_mae_name == "Moving Average"
    assert best_mae_val == pytest.approx(100.0)
    assert best_rmse_name == "Holt Damped Trend"
    assert best_rmse_val == pytest.approx(120.0)


def test_generate_future_forecast_auto_vs_manual_override() -> None:
    sales_df = _make_sample_sales(n_months=24)
    cv_df = run_expanding_window_cv(sales_df, initial_train_size=12)
    cv_summary = summarize_cv_results(cv_df)
    expected_best_mae, _, _ = select_best_model(cv_summary, metric="MAE")

    auto_result = generate_future_forecast(
        sales_df=sales_df,
        horizon=6,
        selection_metric="MAE",
        override_model=None,
        cv_df=cv_df,
    )
    assert auto_result.selection_mode == "Auto (CV Best)"
    assert auto_result.active_model == expected_best_mae
    assert auto_result.recommended_model == expected_best_mae
    assert len(auto_result.forecast_df) == 6
    assert auto_result.forecast_df["month"].min() > sales_df["month"].max()

    override_result = generate_future_forecast(
        sales_df=sales_df,
        horizon=12,
        selection_metric="MAE",
        override_model="Naive Baseline",
        cv_df=cv_df,
    )
    assert override_result.selection_mode == "Manual Override"
    assert override_result.active_model == "Naive Baseline"
    assert override_result.recommended_model == expected_best_mae
    assert len(override_result.forecast_df) == 12
    assert np.allclose(
        override_result.forecast_df["forecast_revenue"].values,
        sales_df["monthly_revenue"].iloc[-1],
    )

    export_df = override_result.to_export_dataframe()
    assert list(export_df.columns) == [
        "month",
        "forecast_revenue",
        "model",
        "data_type",
        "model_used",
        "selection_mode",
        "selection_metric",
        "cv_recommended_model",
        "active_model_cv_mae",
        "active_model_cv_rmse",
        "horizon_months",
        "historical_end_month",
    ]
    assert len(export_df) == 12


def test_invalid_metric_horizon_or_override_raises() -> None:
    sales_df = _make_sample_sales(n_months=18)
    with pytest.raises(ValueError, match="Unsupported selection metric"):
        generate_future_forecast(sales_df, selection_metric="MAPE", force_recompute_cv=True)

    with pytest.raises(ValueError, match="between 1 and 36"):
        generate_future_forecast(sales_df, horizon=0, force_recompute_cv=True)

    with pytest.raises(ValueError, match="Invalid manual override model"):
        generate_future_forecast(
            sales_df, override_model="Prophet", force_recompute_cv=True
        )


@pytest.mark.skipif(
    not (MONTHLY_SALES_CSV.exists() and CV_CSV.exists()),
    reason="Processed Olist forecasting CSVs not present",
)
def test_real_olist_dataset_dynamic_mae_and_rmse_selection() -> None:
    sales_df, quality = load_and_validate_sales_data(MONTHLY_SALES_CSV)
    assert quality.valid_rows == 24

    mae_res = generate_future_forecast(
        sales_df=sales_df,
        horizon=3,
        selection_metric="MAE",
        cv_csv_path=CV_CSV,
    )
    rmse_res = generate_future_forecast(
        sales_df=sales_df,
        horizon=6,
        selection_metric="RMSE",
        cv_csv_path=CV_CSV,
    )

    # On the existing Olist CV results, Moving Average has lowest MAE and Holt Damped Trend has lowest RMSE
    assert mae_res.recommended_model == "Moving Average"
    assert rmse_res.recommended_model == "Holt Damped Trend"
    assert mae_res.active_model == "Moving Average"
    assert rmse_res.active_model == "Holt Damped Trend"
    assert len(mae_res.forecast_df) == 3
    assert len(rmse_res.forecast_df) == 6
    assert "intentionally omitted" in mae_res.interval_note


def _run_forecast_page_for_test() -> None:
    from dashboard.views.sales_forecasting import render_sales_forecasting_page

    render_sales_forecasting_page(lambda fig, height=360: fig)


@pytest.mark.skipif(
    not (MONTHLY_SALES_CSV.exists() and CV_CSV.exists()),
    reason="Processed Olist forecasting CSVs not present",
)
def test_sales_forecasting_ui_renders_and_switches_modes() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_run_forecast_page_for_test).run(timeout=30)
    assert not at.exception
    assert any("Moving Average" in s.value for s in at.success)

    # Switch CV selection metric to RMSE -> should dynamically select Holt Damped Trend
    at.selectbox("forecast_selection_metric").set_value("RMSE").run(timeout=30)
    assert not at.exception
    assert any("Holt Damped Trend" in s.value for s in at.success)

    # Switch to manual override -> should show info banner for Linear Regression
    at.selectbox("forecast_model_choice").set_value("Linear Regression").run(timeout=30)
    assert not at.exception
    assert any("Manual Override Active" in i.value and "Linear Regression" in i.value for i in at.info)
