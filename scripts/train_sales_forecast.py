
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"
MODEL_DIR = PROJECT_ROOT / "models" / "saved_models"

# Load monthly sales data
df = pd.read_csv(DATA_PATH, parse_dates=["month"])
df = df.sort_values("month").reset_index(drop=True)

# Forecast monthly revenue
y = df["monthly_revenue"].astype(float).values

# Time-based split: last 6 months for testing
split_index = len(df) - 6

train_y = y[:split_index]
test_y = y[split_index:]

# Time index as the initial trend feature
X = np.arange(len(df)).reshape(-1, 1)
train_X = X[:split_index]
test_X = X[split_index:]

# Train Linear Regression
model = LinearRegression()
model.fit(train_X, train_y)

predictions = model.predict(test_X)
predictions = np.maximum(predictions, 0)

# Naive baseline: predict the latest training month's revenue
baseline_predictions = np.repeat(train_y[-1], len(test_y))

# Evaluation metrics
def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    non_zero = actual != 0
    if non_zero.any():
        mape = np.mean(
            np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])
        ) * 100
    else:
        mape = np.nan

    return mae, rmse, mape

model_metrics = calculate_metrics(test_y, predictions)
baseline_metrics = calculate_metrics(test_y, baseline_predictions)

print("\nLINEAR REGRESSION RESULTS")
print(f"MAE:  {model_metrics[0]:,.2f}")
print(f"RMSE: {model_metrics[1]:,.2f}")
print(f"MAPE: {model_metrics[2]:.2f}%")

print("\nNAIVE BASELINE RESULTS")
print(f"MAE:  {baseline_metrics[0]:,.2f}")
print(f"RMSE: {baseline_metrics[1]:,.2f}")
print(f"MAPE: {baseline_metrics[2]:.2f}%")

# Save trained model and metadata
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "sales_forecast_model.pkl"

joblib.dump(
    {
        "model": model,
        "training_months": len(train_y),
        "last_training_month": str(df["month"].iloc[split_index - 1].date()),
        "target": "monthly_revenue",
    },
    model_path,
)

# Save test predictions for analysis
results = pd.DataFrame({
    "month": df["month"].iloc[split_index:].values,
    "actual_revenue": test_y,
    "predicted_revenue": predictions,
    "baseline_revenue": baseline_predictions,
})

results_path = PROJECT_ROOT / "data" / "processed" / "forecast_evaluation.csv"
results.to_csv(results_path, index=False)

print("\nEvaluation predictions saved:", results_path)
print("Trained model saved:", model_path)
print("\nForecast model training completed!")
