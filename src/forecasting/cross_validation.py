"""Expanding-window cross-validation and dynamic model selection."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.forecasting.models import SUPPORTED_MODELS, fit_and_forecast


SUPPORTED_METRICS: Tuple[str, ...] = ("MAE", "RMSE")

REQUIRED_CV_COLUMNS = (
    "Validation Month",
    "Training Months",
    "Model",
    "Actual Revenue",
    "Predicted Revenue",
    "Absolute Error",
)


def run_expanding_window_cv(
    sales_df: pd.DataFrame,
    initial_train_size: int = 12,
    moving_avg_window: int = 3,
    date_col: str = "month",
    value_col: str = "monthly_revenue",
) -> pd.DataFrame:
    """Run 1-month-ahead expanding-window cross-validation across all models.

    Args:
        sales_df: Chronologically sorted DataFrame with `month` and `monthly_revenue`.
        initial_train_size: Minimum number of initial training months.
        moving_avg_window: Moving average window used during CV evaluation.
        date_col: Date column name.
        value_col: Target numeric column name.

    Returns:
        DataFrame matching the schema of `forecast_cross_validation.csv`.
    """
    if len(sales_df) <= initial_train_size:
        raise ValueError(
            f"Need more than {initial_train_size} months for expanding-window CV; "
            f"found {len(sales_df)}."
        )

    ordered = sales_df.sort_values(date_col).reset_index(drop=True)
    y = ordered[value_col].astype(float).values
    months = ordered[date_col]

    if not np.isfinite(y).all():
        raise ValueError("Target revenue contains NaN or infinite values.")

    rows: list[dict[str, object]] = []
    for val_idx in range(initial_train_size, len(y)):
        cv_train = y[:val_idx]
        actual = float(y[val_idx])
        val_month = months.iloc[val_idx]

        for model_name in SUPPORTED_MODELS:
            pred = float(
                fit_and_forecast(
                    model_name=model_name,
                    series=cv_train,
                    horizon=1,
                    moving_avg_window=moving_avg_window,
                )[0]
            )
            rows.append(
                {
                    "Validation Month": val_month,
                    "Training Months": len(cv_train),
                    "Model": model_name,
                    "Actual Revenue": actual,
                    "Predicted Revenue": pred,
                    "Absolute Error": abs(actual - pred),
                }
            )

    return pd.DataFrame(rows)


def load_cv_results(cv_csv_path: Path | str) -> pd.DataFrame:
    """Load and validate an existing cross-validation CSV file."""
    path = Path(cv_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Cross-validation file not found at: {path}")

    cv_df = pd.read_csv(path, parse_dates=["Validation Month"])
    missing = [col for col in REQUIRED_CV_COLUMNS if col not in cv_df.columns]
    if missing:
        raise ValueError(f"Cross-validation CSV missing columns: {missing}")

    cv_df = cv_df.dropna(subset=list(REQUIRED_CV_COLUMNS)).copy()
    if cv_df.empty:
        raise ValueError("Cross-validation CSV contains no valid rows.")

    for col in ("Actual Revenue", "Predicted Revenue", "Absolute Error"):
        cv_df[col] = pd.to_numeric(cv_df[col], errors="coerce")
    cv_df = cv_df.dropna(subset=["Actual Revenue", "Predicted Revenue", "Absolute Error"])
    if cv_df.empty:
        raise ValueError("Cross-validation numeric columns contain no valid rows.")

    return cv_df


def load_or_compute_cv_results(
    sales_df: pd.DataFrame,
    cv_csv_path: Optional[Path | str] = None,
    initial_train_size: int = 12,
    moving_avg_window: int = 3,
    force_recompute: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Load saved CV results when aligned with data, or compute dynamically.

    Returns:
        Tuple of (cv_df, source_label) where source_label is 'saved_csv' or 'computed'.
    """
    if not force_recompute and cv_csv_path is not None and Path(cv_csv_path).exists():
        cv_df = load_cv_results(cv_csv_path)
        cv_models = set(cv_df["Model"].unique())
        if set(SUPPORTED_MODELS).issubset(cv_models):
            return cv_df, "saved_csv"

    cv_df = run_expanding_window_cv(
        sales_df=sales_df,
        initial_train_size=initial_train_size,
        moving_avg_window=moving_avg_window,
    )
    return cv_df, "computed"


def summarize_cv_results(cv_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-model MAE, RMSE, and validation fold counts from CV rows."""
    if cv_df is None or cv_df.empty:
        raise ValueError("Cannot summarize empty cross-validation results.")

    missing = [col for col in REQUIRED_CV_COLUMNS if col not in cv_df.columns]
    if missing:
        raise ValueError(f"Cross-validation data missing columns: {missing}")

    summary = (
        cv_df.groupby("Model", as_index=False)
        .agg(
            MAE=("Absolute Error", "mean"),
            RMSE=("Absolute Error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            Validation_Folds=("Validation Month", "nunique"),
        )
        .sort_values("MAE")
        .reset_index(drop=True)
    )
    return summary


def select_best_model(
    cv_summary: pd.DataFrame,
    metric: str = "MAE",
) -> Tuple[str, float, pd.Series]:
    """Dynamically select the lowest-error model from cross-validation summary.

    Args:
        cv_summary: Output from `summarize_cv_results`.
        metric: Evaluation metric used for selection ('MAE' or 'RMSE').

    Returns:
        Tuple of (best_model_name, best_metric_value, winning_row_series).
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported selection metric '{metric}'. "
            f"Choose from {SUPPORTED_METRICS}."
        )
    if cv_summary is None or cv_summary.empty:
        raise ValueError("Cross-validation summary is empty.")
    if metric not in cv_summary.columns:
        raise ValueError(f"Metric column '{metric}' not found in CV summary.")

    valid = cv_summary.dropna(subset=[metric]).copy()
    # Restrict selection to registered models that can actually forecast forward
    valid = valid[valid["Model"].isin(SUPPORTED_MODELS)]
    if valid.empty:
        raise ValueError("No valid supported models available in CV summary.")

    # Deterministic tie-breaking by the complementary metric then model name
    secondary_metric = "RMSE" if metric == "MAE" else "MAE"
    sort_cols = [metric]
    if secondary_metric in valid.columns:
        sort_cols.append(secondary_metric)
    sort_cols.append("Model")

    ranked = valid.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    best_row = ranked.iloc[0]
    return str(best_row["Model"]), float(best_row[metric]), best_row
