
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "reports" / "analysis"
MODEL_DIR = BASE_DIR / "reports" / "models"

CUTOFF_DATE = pd.Timestamp("2018-07-19 00:00:00")
OBSERVATION_END = pd.Timestamp("2018-10-17 23:59:59")

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")
payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="coerce"
)

print("Datasets loaded successfully!")


# --------------------------------------------------
# 3. CUSTOMER MAPPING AND PAYMENT AGGREGATION
# --------------------------------------------------

orders = orders.merge(
    customers[["customer_id", "customer_unique_id"]],
    on="customer_id",
    how="inner",
    validate="many_to_one",
)

payment_summary = payments.groupby("order_id").agg(
    order_payment=("payment_value", "sum")
).reset_index()

orders = orders.merge(
    payment_summary,
    on="order_id",
    how="left",
    validate="one_to_one",
)

orders["order_payment"] = orders["order_payment"].fillna(0)


# --------------------------------------------------
# 4. KEEP VALID DELIVERED ORDERS
# --------------------------------------------------

delivered = orders[
    (orders["order_status"] == "delivered")
    & orders["customer_unique_id"].notna()
    & orders["order_purchase_timestamp"].notna()
].copy()

# Historical data available at prediction cutoff
history = delivered[
    delivered["order_purchase_timestamp"] <= CUTOFF_DATE
].copy()

# Future observation window: target only
future = delivered[
    (delivered["order_purchase_timestamp"] > CUTOFF_DATE)
    & (delivered["order_purchase_timestamp"] <= OBSERVATION_END)
].copy()


# --------------------------------------------------
# 5. CREATE CUSTOMER FEATURES
# --------------------------------------------------

features = history.groupby("customer_unique_id").agg(
    total_orders=("order_id", "nunique"),
    total_spent=("order_payment", "sum"),
    average_order_value=("order_payment", "mean"),
    first_purchase_date=("order_purchase_timestamp", "min"),
    last_purchase_date=("order_purchase_timestamp", "max"),
).reset_index()

features["recency_days"] = (
    CUTOFF_DATE - features["last_purchase_date"]
).dt.total_seconds() / 86400

# Average gap between historical delivered purchases
history = history.sort_values("order_purchase_timestamp")

history["days_between_orders"] = (
    history.groupby("customer_unique_id")[
        "order_purchase_timestamp"
    ].diff().dt.total_seconds() / 86400
)

average_gaps = history.groupby("customer_unique_id")[
    "days_between_orders"
].mean().rename("avg_days_between_orders")

features = features.merge(
    average_gaps,
    on="customer_unique_id",
    how="left",
)

features["customer_tenure_days"] = (
    features["last_purchase_date"] - features["first_purchase_date"]
).dt.total_seconds() / 86400


# Recent customer purchase behavior (historical data only)

for days in [30, 60, 90]:
    window_start = CUTOFF_DATE - pd.Timedelta(days=days)

    recent_orders = history[
        history["order_purchase_timestamp"] > window_start
    ]

    recent_metrics = recent_orders.groupby("customer_unique_id").agg(
        **{
            f"orders_last_{days}_days": ("order_id", "nunique"),
            f"spend_last_{days}_days": ("order_payment", "sum"),
        }
    )

    features = features.merge(
        recent_metrics,
        on="customer_unique_id",
        how="left",
    )

    features[f"orders_last_{days}_days"] = (
        features[f"orders_last_{days}_days"].fillna(0)
    )

    features[f"spend_last_{days}_days"] = (
        features[f"spend_last_{days}_days"].fillna(0)
    )


features["total_spent"] = features["total_spent"].round(2)
features["average_order_value"] = features["average_order_value"].round(2)

features = features.drop(
    columns=["first_purchase_date", "last_purchase_date"]
)


# --------------------------------------------------
# 6. CREATE TARGET LABEL
# --------------------------------------------------

repeat_customers = set(future["customer_unique_id"].unique())

features["repeat_purchase"] = (
    features["customer_unique_id"].isin(repeat_customers).astype(int)
)

print("\nTARGET DISTRIBUTION")
print(features["repeat_purchase"].value_counts())


# --------------------------------------------------
# 7. PREPARE MODEL DATA
# --------------------------------------------------


feature_columns = [
    "total_orders",
    "total_spent",
    "average_order_value",
    "recency_days",
    "avg_days_between_orders",
    "customer_tenure_days",
    "orders_last_30_days",
    "spend_last_30_days",
    "orders_last_60_days",
    "spend_last_60_days",
    "orders_last_90_days",
    "spend_last_90_days",
]


X = features[feature_columns].replace([np.inf, -np.inf], np.nan)
y = features["repeat_purchase"]


# Split 1: Keep 20% data for final testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split 2: Divide remaining data into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val,
)

print("\nTraining customers:", len(X_train))
print("Validation customers:", len(X_val))
print("Testing customers:", len(X_test))

print("Training repeat customers:", int(y_train.sum()))
print("Validation repeat customers:", int(y_val.sum()))
print("Testing repeat customers:", int(y_test.sum()))




# --------------------------------------------------
# 8. TRAIN MODELS
# --------------------------------------------------

# --------------------------------------------------
# 8. TRAIN MODELS
# --------------------------------------------------

models = {}

# Logistic Regression hyperparameter tuning
for c_value in [0.001, 0.01, 0.1, 1.0, 10.0]:

    models[f"Logistic Regression (C={c_value})"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])

# Random Forest baseline
models["Random Forest"] = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

# --------------------------------------------------

# --------------------------------------------------
# 9. TRAIN, VALIDATE AND SELECT MODEL
# --------------------------------------------------

results = []
best_model = None
best_model_name = None
best_average_precision = -1
best_threshold = 0.5

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train only on training data
    model.fit(X_train, y_train)

    # Evaluate on validation data
    val_probabilities = model.predict_proba(X_val)[:, 1]

    val_average_precision = average_precision_score(
        y_val, val_probabilities
    )

    val_roc_auc = roc_auc_score(
        y_val, val_probabilities
    )

    # Tune threshold using validation data only
    precision_values, recall_values, thresholds = (
        precision_recall_curve(y_val, val_probabilities)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (precision_values[:-1] + recall_values[:-1] + 1e-10)
    )

    best_threshold_index = np.argmax(f1_values)
    optimal_threshold = thresholds[best_threshold_index]

    val_predictions = (
        val_probabilities >= optimal_threshold
    ).astype(int)

    val_precision = precision_score(
        y_val, val_predictions, zero_division=0
    )
    val_recall = recall_score(
        y_val, val_predictions, zero_division=0
    )
    val_f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    results.append({
        "model": name,
        "validation_average_precision": val_average_precision,
        "validation_roc_auc": val_roc_auc,
        "optimal_threshold": optimal_threshold,
        "validation_precision": val_precision,
        "validation_recall": val_recall,
        "validation_f1": val_f1,
    })

    print(f"Validation Average Precision: {val_average_precision:.4f}")
    print(f"Validation ROC-AUC: {val_roc_auc:.4f}")
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    print(f"Validation Precision: {val_precision:.4f}")
    print(f"Validation Recall: {val_recall:.4f}")
    print(f"Validation F1-score: {val_f1:.4f}")

    # Select model using validation Average Precision
    if val_average_precision > best_average_precision:
        best_average_precision = val_average_precision
        best_model = model
        best_model_name = name
        best_threshold = optimal_threshold


# --------------------------------------------------
# FEATURE COEFFICIENT ANALYSIS
# --------------------------------------------------

if best_model_name == "Logistic Regression":

    coefficients = best_model.named_steps["model"].coef_[0]

    coefficient_df = pd.DataFrame({
        "feature": feature_columns,
        "coefficient": coefficients,
        "absolute_importance": np.abs(coefficients),
    })

    coefficient_df = coefficient_df.sort_values(
        "absolute_importance",
        ascending=False,
    )

    print("\nFEATURE COEFFICIENT ANALYSIS")
    print(coefficient_df.to_string(index=False))

    coefficient_df.to_csv(
        OUTPUT_DIR / "repeat_purchase_feature_coefficients.csv",
        index=False,
    )

# --------------------------------------------------
# 10. FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\nFinal evaluation on test data...")

test_probabilities = best_model.predict_proba(X_test)[:, 1]

best_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_average_precision = average_precision_score(
    y_test, test_probabilities
)

test_roc_auc = roc_auc_score(
    y_test, test_probabilities
)

test_precision = precision_score(
    y_test, best_predictions, zero_division=0
)

test_recall = recall_score(
    y_test, best_predictions, zero_division=0
)

test_f1 = f1_score(
    y_test, best_predictions, zero_division=0
)

print(f"\nSelected Model: {best_model_name}")
print(f"Test Average Precision: {test_average_precision:.4f}")
print(f"Test ROC-AUC: {test_roc_auc:.4f}")
print(f"Validation-selected Threshold: {best_threshold:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1-score: {test_f1:.4f}")

# --------------------------------------------------

# --------------------------------------------------
# 10. SAVE RESULTS AND MODEL
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results).sort_values(
    "validation_average_precision",
    ascending=False,
)

results_df.to_csv(
    OUTPUT_DIR / "repeat_purchase_model_metrics.csv",
    index=False,
)

# Save test predictions
prediction_output = features.loc[
    X_test.index,
    ["customer_unique_id", "repeat_purchase"]
].copy()

prediction_output["predicted_probability"] = test_probabilities

prediction_output["predicted_repeat_purchase"] = best_predictions

prediction_output["prediction_threshold"] = best_threshold

prediction_output.to_csv(
    OUTPUT_DIR / "repeat_purchase_test_predictions.csv",
    index=False,
)

# Save selected model
joblib.dump(
    best_model,
    MODEL_DIR / "repeat_purchase_model.joblib",
)

# Save model summary
metrics = {
    "best_model": best_model_name,
    "validation_average_precision": float(best_average_precision),
    "test_average_precision": float(test_average_precision),
    "test_roc_auc": float(test_roc_auc),
    "optimal_threshold": float(best_threshold),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "test_f1_score": float(test_f1),
    "cutoff_date": str(CUTOFF_DATE),
    "observation_end": str(OBSERVATION_END),
    "total_customers": int(len(features)),
    "repeat_customers": int(y.sum()),
    "non_repeat_customers": int((y == 0).sum()),
    "feature_columns": feature_columns,
}

with open(
    OUTPUT_DIR / "repeat_purchase_model_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 11. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("REPEAT PURCHASE PREDICTION - FINAL REPORT")
print("=" * 55)

print("\nModel comparison:")
print(results_df.to_string(index=False))

print("\nSelected model:", best_model_name)
print("Selected threshold:", round(best_threshold, 4))

print("\nFinal Test Metrics:")
print(f"Average Precision: {test_average_precision:.4f}")
print(f"ROC-AUC: {test_roc_auc:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1-score: {test_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_predictions,
    zero_division=0,
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, best_predictions))

print("\nFiles saved:")
print(OUTPUT_DIR / "repeat_purchase_model_metrics.csv")
print(OUTPUT_DIR / "repeat_purchase_test_predictions.csv")
print(OUTPUT_DIR / "repeat_purchase_model_summary.json")
print(MODEL_DIR / "repeat_purchase_model.joblib")

print("\nRepeat Purchase Prediction completed!")
