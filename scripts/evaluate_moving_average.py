

import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=["month"])
df = df.sort_values("month").reset_index(drop=True)

y = df["monthly_revenue"].astype(float)

# Chronological train-test split
split_index = len(df) - 6

train = y.iloc[:split_index]
test = y.iloc[split_index:]

# 3-Month Moving Average Forecast
history = list(train)
moving_average_predictions = []

for actual in test:
    prediction = np.mean(history[-3:])
    moving_average_predictions.append(prediction)
    history.append(actual)

# Naive baseline
baseline_predictions = np.repeat(
    train.iloc[-1], len(test)
)

# Evaluation function
def evaluate(actual, predicted):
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

    return mae, rmse, mape


# Calculate metrics
ma_metrics = evaluate(test.values, moving_average_predictions)
baseline_metrics = evaluate(test.values, baseline_predictions)

# Save predictions
results = pd.DataFrame({
    "month": df["month"].iloc[split_index:].values,
    "actual_revenue": test.values,
    "moving_average": moving_average_predictions,
    "baseline": baseline_predictions,
})

# Display results
print("\nMOVING AVERAGE RESULTS")
print(f"MAE:  {ma_metrics[0]:,.2f}")
print(f"RMSE: {ma_metrics[1]:,.2f}")
print(f"MAPE: {ma_metrics[2]:.2f}%")

print("\nNAIVE BASELINE RESULTS")
print(f"MAE:  {baseline_metrics[0]:,.2f}")
print(f"RMSE: {baseline_metrics[1]:,.2f}")
print(f"MAPE: {baseline_metrics[2]:.2f}%")

print("\nPREDICTION COMPARISON")
print(results.to_string(index=False))

# Save evaluation CSV
output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "moving_average_evaluation.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("\nMoving Average evaluation completed!")

