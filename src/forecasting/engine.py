"""End-to-end automated forecasting orchestration engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.forecasting.cross_validation import (
    SUPPORTED_METRICS,
    load_or_compute_cv_results,
    select_best_model,
    summarize_cv_results,
)
from src.forecasting.models import SUPPORTED_MODELS, fit_and_forecast
from src.forecasting.validation import DataQualitySummary, validate_sales_dataframe


SUPPORTED_HORIZONS: Tuple[int, ...] = (3, 6, 12)


@dataclass(frozen=True)
class ForecastResult:
    """Structured output from automated or manually overridden forecasting."""

    forecast_df: pd.DataFrame
    cv_summary: pd.DataFrame
    cv_details: pd.DataFrame
    recommended_model: str
    active_model: str
    selection_metric: str
    selection_mode: str  # "Auto (CV Best)" | "Manual Override"
    recommended_metric_value: float
    active_model_cv_mae: float
    active_model_cv_rmse: float
    horizon_months: int
    moving_avg_window: int
    cv_source: str
    data_quality: DataQualitySummary
    interval_note: str
    limitations_note: str

    def to_export_dataframe(self) -> pd.DataFrame:
        """Build a clean, self-documenting DataFrame for CSV export."""
        export_df = self.forecast_df.copy()
        export_df["month"] = pd.to_datetime(export_df["month"]).dt.strftime("%Y-%m-%d")
        export_df["forecast_revenue"] = export_df["forecast_revenue"].round(2)
        export_df["model_used"] = self.active_model
        export_df["selection_mode"] = self.selection_mode
        export_df["selection_metric"] = self.selection_metric
        export_df["cv_recommended_model"] = self.recommended_model
        export_df["active_model_cv_mae"] = round(self.active_model_cv_mae, 2)
        export_df["active_model_cv_rmse"] = round(self.active_model_cv_rmse, 2)
        export_df["horizon_months"] = self.horizon_months
        export_df["historical_end_month"] = self.data_quality.end_month.strftime(
            "%Y-%m-%d"
        )
        return export_df


def build_interval_assessment(n_observations: int, active_model: str) -> str:
    """Explain statistical justification for omitting parametric prediction intervals."""
    return (
        f"Prediction intervals are intentionally omitted for {active_model} because "
        f"the historical series contains only {n_observations} monthly observations "
        "(including early ramp-up months with R$0.00 and R$19.62 revenue). Parametric "
        "normal-error intervals require larger stationary samples (typically n >= 30) "
        "and homoscedastic, uncorrelated residuals; displaying analytical bands here "
        "would be statistically misleading. Use the cross-validation MAE and RMSE "
        "metrics to gauge historical one-step error magnitude."
    )


def build_limitations_note(data_quality: DataQualitySummary) -> str:
    """Build an explicit limitation statement grounded in the observed dataset."""
    end_label = data_quality.end_month.strftime("%B %Y")
    start_label = data_quality.start_month.strftime("%B %Y")
    return (
        f"Historical series spans {start_label} to {end_label} "
        f"({data_quality.valid_rows} months). Lowest cross-validation error indicates "
        "better historical 1-month-ahead performance on this limited sample, not "
        "guaranteed future accuracy. Future revenue projections are exploratory and "
        "do not model external seasonality shocks or post-2018 business changes."
    )


def generate_future_forecast(
    sales_df: pd.DataFrame,
    horizon: int = 3,
    selection_metric: str = "MAE",
    override_model: Optional[str] = None,
    cv_df: Optional[pd.DataFrame] = None,
    cv_csv_path: Optional[str] = None,
    moving_avg_window: int = 3,
    initial_train_size: int = 12,
    force_recompute_cv: bool = False,
) -> ForecastResult:
    """Connect expanding-window CV selection to future monthly revenue forecasting.

    Args:
        sales_df: Historical monthly sales DataFrame (`month`, `monthly_revenue`).
        horizon: Number of future months to forecast (e.g., 3, 6, 12).
        selection_metric: CV ranking metric ('MAE' or 'RMSE').
        override_model: Optional manual model name from `SUPPORTED_MODELS`. If None
            or 'Auto (CV Best)', the CV-recommended model is used automatically.
        cv_df: Optional preloaded cross-validation DataFrame.
        cv_csv_path: Optional path to `forecast_cross_validation.csv`.
        moving_avg_window: Window size for Moving Average forecasting.
        initial_train_size: Minimum training window if CV must be computed.
        force_recompute_cv: When True, recomputes CV directly from `sales_df`.

    Returns:
        ForecastResult containing future predictions, CV metrics, and provenance.
    """
    if selection_metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported selection metric '{selection_metric}'. "
            f"Must be one of {SUPPORTED_METRICS}."
        )
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool):
        raise ValueError("Forecast horizon must be an integer.")
    if horizon < 1 or horizon > 36:
        raise ValueError("Forecast horizon must be between 1 and 36 months.")

    cleaned_df, quality = validate_sales_dataframe(sales_df, min_months=3)

    if cv_df is not None:
        resolved_cv_df = cv_df.copy()
        cv_source = "provided_dataframe"
    else:
        resolved_cv_df, cv_source = load_or_compute_cv_results(
            sales_df=cleaned_df,
            cv_csv_path=cv_csv_path,
            initial_train_size=initial_train_size,
            moving_avg_window=moving_avg_window,
            force_recompute=force_recompute_cv,
        )

    cv_summary = summarize_cv_results(resolved_cv_df)
    recommended_model, best_metric_val, _ = select_best_model(
        cv_summary, metric=selection_metric
    )

    if override_model and override_model != "Auto (CV Best)":
        if override_model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Invalid manual override model '{override_model}'. "
                f"Choose from {SUPPORTED_MODELS}."
            )
        active_model = override_model
        selection_mode = "Manual Override"
    else:
        active_model = recommended_model
        selection_mode = "Auto (CV Best)"

    active_row = cv_summary[cv_summary["Model"] == active_model]
    if active_row.empty:
        active_mae = float("nan")
        active_rmse = float("nan")
    else:
        active_mae = float(active_row.iloc[0]["MAE"])
        active_rmse = float(active_row.iloc[0]["RMSE"])

    history = cleaned_df["monthly_revenue"].astype(float).values
    predictions = fit_and_forecast(
        model_name=active_model,
        series=history,
        horizon=int(horizon),
        moving_avg_window=int(moving_avg_window),
    )

    last_month = quality.end_month
    future_months = [
        last_month + pd.DateOffset(months=step)
        for step in range(1, int(horizon) + 1)
    ]

    forecast_df = pd.DataFrame(
        {
            "month": future_months,
            "forecast_revenue": predictions,
            "model": active_model,
            "data_type": "Future Forecast",
        }
    )

    return ForecastResult(
        forecast_df=forecast_df,
        cv_summary=cv_summary,
        cv_details=resolved_cv_df,
        recommended_model=recommended_model,
        active_model=active_model,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
        recommended_metric_value=best_metric_val,
        active_model_cv_mae=active_mae,
        active_model_cv_rmse=active_rmse,
        horizon_months=int(horizon),
        moving_avg_window=int(moving_avg_window),
        cv_source=cv_source,
        data_quality=quality,
        interval_note=build_interval_assessment(quality.valid_rows, active_model),
        limitations_note=build_limitations_note(quality),
    )
