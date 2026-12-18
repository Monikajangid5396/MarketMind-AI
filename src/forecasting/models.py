"""Forecasting model implementations and unified model registry."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing


SUPPORTED_MODELS: Tuple[str, ...] = (
    "Moving Average",
    "Naive Baseline",
    "Holt Linear Trend",
    "Holt Damped Trend",
    "Linear Regression",
)


def _validate_series_and_horizon(
    series: np.ndarray | list[float],
    horizon: int,
    min_length: int = 1,
) -> np.ndarray:
    """Convert input series to a validated 1-D finite float array."""
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool):
        raise ValueError("Forecast horizon must be an integer.")
    if horizon < 1 or horizon > 36:
        raise ValueError("Forecast horizon must be between 1 and 36 months.")

    arr = np.asarray(series, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Time series must be 1-dimensional.")
    if len(arr) < min_length:
        raise ValueError(
            f"At least {min_length} historical observations are required; got {len(arr)}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Time series contains NaN or infinite values.")
    return arr


def forecast_moving_average(
    series: np.ndarray | list[float],
    horizon: int,
    window_size: int = 3,
) -> np.ndarray:
    """Generate recursive non-negative moving average forecasts."""
    arr = _validate_series_and_horizon(series, horizon, min_length=1)
    if window_size < 1:
        raise ValueError("Moving average window size must be at least 1.")

    effective_window = min(int(window_size), len(arr))
    history = arr.tolist()
    preds: list[float] = []
    for _ in range(horizon):
        recent = history[-effective_window:]
        pred = max(0.0, float(np.mean(recent)))
        preds.append(pred)
        history.append(pred)
    return np.asarray(preds, dtype=float)


def forecast_naive_baseline(
    series: np.ndarray | list[float],
    horizon: int,
    **_kwargs: object,
) -> np.ndarray:
    """Repeat the most recent observed value across the forecast horizon."""
    arr = _validate_series_and_horizon(series, horizon, min_length=1)
    last_val = max(0.0, float(arr[-1]))
    return np.repeat(last_val, horizon).astype(float)


def forecast_holt_linear(
    series: np.ndarray | list[float],
    horizon: int,
    **_kwargs: object,
) -> np.ndarray:
    """Fit Holt's additive linear trend exponential smoothing model."""
    arr = _validate_series_and_horizon(series, horizon, min_length=4)
    model = ExponentialSmoothing(
        arr,
        trend="add",
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)
    preds = np.asarray(model.forecast(horizon), dtype=float)
    if not np.isfinite(preds).all():
        raise ValueError("Holt Linear Trend produced non-finite forecast values.")
    return np.maximum(preds, 0.0)


def forecast_holt_damped(
    series: np.ndarray | list[float],
    horizon: int,
    **_kwargs: object,
) -> np.ndarray:
    """Fit Holt's damped additive trend exponential smoothing model."""
    arr = _validate_series_and_horizon(series, horizon, min_length=4)
    model = ExponentialSmoothing(
        arr,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)
    preds = np.asarray(model.forecast(horizon), dtype=float)
    if not np.isfinite(preds).all():
        raise ValueError("Holt Damped Trend produced non-finite forecast values.")
    return np.maximum(preds, 0.0)


def forecast_linear_regression(
    series: np.ndarray | list[float],
    horizon: int,
    **_kwargs: object,
) -> np.ndarray:
    """Fit OLS linear regression on sequential time index and extrapolate."""
    arr = _validate_series_and_horizon(series, horizon, min_length=2)
    n = len(arr)
    x_train = np.arange(n, dtype=float).reshape(-1, 1)
    x_future = np.arange(n, n + horizon, dtype=float).reshape(-1, 1)
    model = LinearRegression()
    model.fit(x_train, arr)
    preds = np.asarray(model.predict(x_future), dtype=float)
    return np.maximum(preds, 0.0)


MODEL_REGISTRY: Dict[str, Callable[..., np.ndarray]] = {
    "Moving Average": forecast_moving_average,
    "Naive Baseline": forecast_naive_baseline,
    "Holt Linear Trend": forecast_holt_linear,
    "Holt Damped Trend": forecast_holt_damped,
    "Linear Regression": forecast_linear_regression,
}


def fit_and_forecast(
    model_name: str,
    series: np.ndarray | list[float],
    horizon: int,
    moving_avg_window: int = 3,
) -> np.ndarray:
    """Dispatch forecast generation to the named model in `MODEL_REGISTRY`.

    Args:
        model_name: One of `SUPPORTED_MODELS`.
        series: 1-D historical revenue array.
        horizon: Number of future months to predict.
        moving_avg_window: Window size used when `model_name == "Moving Average"`.

    Returns:
        1-D numpy float array of non-negative predictions of length `horizon`.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Supported models: {list(SUPPORTED_MODELS)}"
        )

    forecaster = MODEL_REGISTRY[model_name]
    if model_name == "Moving Average":
        return forecaster(series, horizon, window_size=moving_avg_window)
    return forecaster(series, horizon)
