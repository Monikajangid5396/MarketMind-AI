
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

LINEAR_FILE = DATA_DIR / "forecast_evaluation.csv"
MOVING_AVERAGE_FILE = DATA_DIR / "moving_average_evaluation.csv"
OUTPUT_FILE = DATA_DIR / "model_metrics.csv"


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    non_zero = actual != 0
    mape = (
        np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
        if non_zero.any()
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


# Load saved prediction results
linear_df = pd.read_csv(LINEAR_FILE)
moving_df = pd.read_csv(MOVING_AVERAGE_FILE)

# Verify evaluation periods match
if not linear_df["month"].equals(moving_df["month"]):
    raise ValueError("Evaluation periods do not match.")

if not np.allclose(
    linear_df["actual_revenue"],
    moving_df["actual_revenue"]
):
    raise ValueError("Actual revenue values do not match.")

# Calculate metrics dynamically
results = []

models = [
    (
        "Linear Regression",
        linear_df["actual_revenue"],
        linear_df["predicted_revenue"]
    ),
    (
        "Naive Baseline",
        linear_df["actual_revenue"],
        linear_df["baseline_revenue"]
    ),
    (
        "3-Month Moving Average",
        moving_df["actual_revenue"],
        moving_df["moving_average"]
    )
]

for model_name, actual, predicted in models:
    metrics = calculate_metrics(actual, predicted)
    results.append({
        "Model": model_name,
        **metrics
    })

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(OUTPUT_FILE, index=False)

print("\nDYNAMIC MODEL EVALUATION RESULTS")
print(metrics_df.round(2).to_string(index=False))

print(f"\nMetrics saved successfully: {OUTPUT_FILE}")
