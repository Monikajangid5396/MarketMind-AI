
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf
# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "holt_winters_evaluation.csv"
)

METRICS_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "forecast_model_comparison.csv"
)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["month"])

df = df.sort_values("month").reset_index(drop=True)

y = df["monthly_revenue"].astype(float).values

if len(y) < 12:
    raise ValueError(
        "At least 12 months of data are required."
    )

if not np.isfinite(y).all():
    raise ValueError("Revenue contains invalid values.")

# Last 6 months for testing
split_index = len(y) - 6

train = y[:split_index]
test = y[split_index:]

# -------------------------------------------------
# HOLT'S EXPONENTIAL SMOOTHING MODELS
# -------------------------------------------------

holt_model = ExponentialSmoothing(
    train,
    trend="add",
    seasonal=None,
    initialization_method="estimated"
).fit(optimized=True)

holt_predictions = np.maximum(
    holt_model.forecast(len(test)),
    0
)

# Damped trend model
damped_model = ExponentialSmoothing(
    train,
    trend="add",
    damped_trend=True,
    seasonal=None,
    initialization_method="estimated"
).fit(optimized=True)

damped_predictions = np.maximum(
    damped_model.forecast(len(test)),
    0
)

# -------------------------------------------------
# LINEAR REGRESSION
# -------------------------------------------------

X_train = np.arange(len(train)).reshape(-1, 1)

X_test = np.arange(
    len(train),
    len(y)
).reshape(-1, 1)

linear_model = LinearRegression()

linear_model.fit(X_train, train)

linear_predictions = np.maximum(
    linear_model.predict(X_test),
    0
)

# -------------------------------------------------
# MOVING AVERAGE (RECURSIVE)
# -------------------------------------------------

history = list(train)

moving_predictions = []

for _ in range(len(test)):

    prediction = np.mean(history[-3:])

    moving_predictions.append(max(0, prediction))

    history.append(prediction)

moving_predictions = np.array(moving_predictions)

# -------------------------------------------------
# NAIVE BASELINE
# -------------------------------------------------

baseline_predictions = np.repeat(
    train[-1],
    len(test)
)

# -------------------------------------------------
# METRIC CALCULATION
# -------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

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


# -------------------------------------------------
# MODEL COMPARISON
# -------------------------------------------------

models = {
    "Holt Linear Trend": holt_predictions,
    "Holt Damped Trend": damped_predictions,
    "Linear Regression": linear_predictions,
    "Moving Average": moving_predictions,
    "Naive Baseline": baseline_predictions
}

metrics = []

for model_name, predictions in models.items():

    mae, rmse, mape = calculate_metrics(
        test,
        predictions
    )

    metrics.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

metrics_df = pd.DataFrame(metrics)

metrics_df = metrics_df.sort_values(
    "MAPE"
).reset_index(drop=True)

# -------------------------------------------------
# RESIDUAL ANALYSIS
# -------------------------------------------------

residuals = pd.DataFrame({
    "month": df["month"].iloc[split_index:].values,
    "actual_revenue": test
})

for model_name, predictions in models.items():

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
    )

    residuals[f"{safe_name}_predicted"] = predictions

    residuals[f"{safe_name}_residual"] = (
        test - predictions
    )

    residuals[f"{safe_name}_absolute_error"] = (
        np.abs(test - predictions)
    )

RESIDUAL_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "forecast_residual_analysis.csv"
)

residuals.to_csv(
    RESIDUAL_PATH,
    index=False
)

print("\nRESIDUAL ANALYSIS")

print(
    residuals.to_string(
        index=False,
        float_format=lambda x: f"{x:,.2f}"
    )
)

print("\nResidual analysis saved:", RESIDUAL_PATH)

# -------------------------------------------------
# RESIDUAL SUMMARY METRICS
# -------------------------------------------------

residual_summary = []

for model_name, predictions in models.items():

    model_residuals = test - predictions

    residual_summary.append({
        "Model": model_name,
        "Mean Residual": np.mean(model_residuals),
        "Residual Std Dev": np.std(
            model_residuals,
            ddof=1
        ),
        "Mean Absolute Error": np.mean(
            np.abs(model_residuals)
        ),
        "Max Overestimation": np.min(model_residuals),
        "Max Underestimation": np.max(model_residuals)
    })

residual_summary_df = pd.DataFrame(
    residual_summary
)

RESIDUAL_METRICS_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "residual_summary_metrics.csv"
)

residual_summary_df.to_csv(
    RESIDUAL_METRICS_PATH,
    index=False
)

print("\nRESIDUAL SUMMARY METRICS")

print(
    residual_summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.2f}"
    )
)

print(
    "\nResidual summary saved:",
    RESIDUAL_METRICS_PATH
)

# -------------------------------------------------
# RESIDUAL AUTOCORRELATION (ACF) ANALYSIS
# -------------------------------------------------

acf_results = []

for model_name, predictions in models.items():

    model_residuals = test - predictions

    # Six test observations are too few for
    # statistically reliable autocorrelation analysis.
    # Calculate lag 1-3 for exploratory inspection only.

    acf_values = acf(
        model_residuals,
        nlags=3,
        fft=False
    )

    for lag, acf_value in enumerate(acf_values):

        acf_results.append({
            "Model": model_name,
            "Lag": lag,
            "Autocorrelation": acf_value
        })

acf_df = pd.DataFrame(acf_results)

ACF_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "forecast_acf_analysis.csv"
)

acf_df.to_csv(
    ACF_PATH,
    index=False
)

print("\nRESIDUAL AUTOCORRELATION ANALYSIS")

print(
    acf_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nACF analysis saved:", ACF_PATH)

print(
    "\nNOTE: ACF results are exploratory only. "
    "The six-month test sample is too small "
    "for reliable statistical conclusions."
)

# -------------------------------------------------
# SAVE PREDICTIONS
# -------------------------------------------------

results = pd.DataFrame({
    "month": df["month"].iloc[split_index:].values,
    "actual_revenue": test,
    "holt_linear": holt_predictions,
    "holt_damped": damped_predictions,
    "linear_regression": linear_predictions,
    "moving_average": moving_predictions,
    "baseline": baseline_predictions
})

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(OUTPUT_PATH, index=False)

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)

# -------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------

print("\nADVANCED FORECASTING MODEL COMPARISON")

print(
    metrics_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "MAPE": "{:.2f}%".format
        }
    )
)

print("\nBEST MODEL:", metrics_df.iloc[0]["Model"])

print(
    "\nEvaluation period:",
    df["month"].iloc[split_index].strftime("%B %Y"),
    "to",
    df["month"].iloc[-1].strftime("%B %Y")
)

print("\nPredictions saved:", OUTPUT_PATH)

print("Model comparison saved:", METRICS_PATH)
