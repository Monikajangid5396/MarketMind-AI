"""Data loading and validation utilities for sales forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataQualitySummary:
    """Summary of validation checks performed on a monthly sales series."""

    raw_rows: int
    valid_rows: int
    dropped_rows: int
    duplicate_months_aggregated: int
    zero_revenue_months: int
    start_month: pd.Timestamp
    end_month: pd.Timestamp
    warnings: Tuple[str, ...]


def validate_sales_dataframe(
    df: pd.DataFrame,
    min_months: int = 3,
    date_col: str = "month",
    value_col: str = "monthly_revenue",
) -> Tuple[pd.DataFrame, DataQualitySummary]:
    """Validate, clean, and normalize a monthly revenue DataFrame.

    Args:
        df: Input DataFrame containing monthly timestamps and revenue values.
        min_months: Minimum number of valid monthly observations required.
        date_col: Column name for month timestamps.
        value_col: Column name for revenue values.

    Returns:
        Tuple of (cleaned DataFrame sorted chronologically, DataQualitySummary).

    Raises:
        ValueError: If required columns are missing, data is empty, negative
            revenue values remain, or fewer than `min_months` valid rows exist.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Sales dataset must be a non-empty pandas DataFrame.")

    required_cols = {date_col, value_col}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Sales dataset is missing required columns: {sorted(missing_cols)}"
        )

    raw_rows = len(df)
    if raw_rows == 0:
        raise ValueError("Sales dataset contains zero rows.")

    cleaned = df.copy()
    cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")
    cleaned[value_col] = pd.to_numeric(cleaned[value_col], errors="coerce")

    # Reject infinities explicitly by coercing them to NaN before dropping
    cleaned[value_col] = cleaned[value_col].replace([np.inf, -np.inf], np.nan)

    valid_mask = cleaned[date_col].notna() & cleaned[value_col].notna()
    dropped_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    if cleaned.empty:
        raise ValueError("No valid monthly revenue records remain after cleaning.")

    warnings_list: list[str] = []
    if dropped_rows > 0:
        warnings_list.append(
            f"Dropped {dropped_rows} row(s) with missing or invalid dates/revenue."
        )

    # Check for negative revenue values
    negative_count = int((cleaned[value_col] < 0).sum())
    if negative_count > 0:
        raise ValueError(
            f"Sales dataset contains {negative_count} negative revenue value(s)."
        )

    # Normalize to month start and aggregate duplicates if any
    cleaned[date_col] = cleaned[date_col].dt.to_period("M").dt.to_timestamp()
    duplicate_count = int(cleaned.duplicated(subset=[date_col]).sum())
    if duplicate_count > 0:
        agg_dict: dict[str, str] = {value_col: "sum"}
        if "total_orders" in cleaned.columns:
            cleaned["total_orders"] = pd.to_numeric(
                cleaned["total_orders"], errors="coerce"
            ).fillna(0)
            agg_dict["total_orders"] = "sum"
        cleaned = cleaned.groupby(date_col, as_index=False).agg(agg_dict)
        warnings_list.append(
            f"Aggregated {duplicate_count} duplicate monthly row(s) by month."
        )

    cleaned = cleaned.sort_values(date_col).reset_index(drop=True)

    if len(cleaned) < min_months:
        raise ValueError(
            f"At least {min_months} valid months of historical data are required; "
            f"found {len(cleaned)}."
        )

    zero_months = int((cleaned[value_col] == 0).sum())
    if zero_months > 0:
        warnings_list.append(
            f"Dataset includes {zero_months} month(s) with R$0.00 revenue, which "
            "can inflate percentage errors and trend variance."
        )

    if len(cleaned) < 30:
        warnings_list.append(
            f"Small historical sample ({len(cleaned)} months): model rankings "
            "and error metrics are exploratory and do not guarantee future accuracy."
        )

    summary = DataQualitySummary(
        raw_rows=raw_rows,
        valid_rows=len(cleaned),
        dropped_rows=dropped_rows,
        duplicate_months_aggregated=duplicate_count,
        zero_revenue_months=zero_months,
        start_month=cleaned[date_col].min(),
        end_month=cleaned[date_col].max(),
        warnings=tuple(warnings_list),
    )

    return cleaned, summary


def load_and_validate_sales_data(
    csv_path: Path | str,
    min_months: int = 3,
    date_col: str = "month",
    value_col: str = "monthly_revenue",
) -> Tuple[pd.DataFrame, DataQualitySummary]:
    """Load a monthly sales CSV file and validate its contents.

    Args:
        csv_path: Path to the CSV file.
        min_months: Minimum valid months required.
        date_col: Column name for dates.
        value_col: Column name for monthly revenue.

    Returns:
        Tuple of (validated DataFrame, DataQualitySummary).

    Raises:
        FileNotFoundError: If `csv_path` does not exist.
        ValueError: If CSV parsing or data validation fails.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Monthly sales dataset not found at: {path}")

    raw_df = pd.read_csv(path)
    return validate_sales_dataframe(
        raw_df,
        min_months=min_months,
        date_col=date_col,
        value_col=value_col,
    )
