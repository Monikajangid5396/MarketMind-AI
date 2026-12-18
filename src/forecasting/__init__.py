"""Modular forecasting engine for MarketMind AI."""

from src.forecasting.cross_validation import (
    SUPPORTED_METRICS,
    load_cv_results,
    load_or_compute_cv_results,
    run_expanding_window_cv,
    select_best_model,
    summarize_cv_results,
)
from src.forecasting.engine import (
    SUPPORTED_HORIZONS,
    ForecastResult,
    build_interval_assessment,
    build_limitations_note,
    generate_future_forecast,
)
from src.forecasting.models import (
    MODEL_REGISTRY,
    SUPPORTED_MODELS,
    fit_and_forecast,
    forecast_holt_damped,
    forecast_holt_linear,
    forecast_linear_regression,
    forecast_moving_average,
    forecast_naive_baseline,
)
from src.forecasting.validation import (
    DataQualitySummary,
    load_and_validate_sales_data,
    validate_sales_dataframe,
)

__all__ = [
    "DataQualitySummary",
    "ForecastResult",
    "MODEL_REGISTRY",
    "SUPPORTED_HORIZONS",
    "SUPPORTED_METRICS",
    "SUPPORTED_MODELS",
    "build_interval_assessment",
    "build_limitations_note",
    "fit_and_forecast",
    "forecast_holt_damped",
    "forecast_holt_linear",
    "forecast_linear_regression",
    "forecast_moving_average",
    "forecast_naive_baseline",
    "generate_future_forecast",
    "load_and_validate_sales_data",
    "load_cv_results",
    "load_or_compute_cv_results",
    "run_expanding_window_cv",
    "select_best_model",
    "summarize_cv_results",
    "validate_sales_dataframe",
]
