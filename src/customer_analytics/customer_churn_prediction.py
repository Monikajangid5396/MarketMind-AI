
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

CUTOFF_DATE = pd.Timestamp("2018-04-20 00:00:00")
OBSERVATION_END = pd.Timestamp("2018-10-17 23:59:59")

RANDOM_STATE = 42

print("Customer Churn Prediction - Configuration loaded!")
print("Prediction cutoff:", CUTOFF_DATE)
print("Observation end:", OBSERVATION_END)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")

customers = pd.read_csv(DATA_DIR / "olist_customers_dataset.csv")

payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce",
)

print("\nDatasets loaded successfully!")

print("Orders:", orders.shape)
print("Customers:", customers.shape)
print("Payments:", payments.shape)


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

print("\nCustomer mapping and payment aggregation completed!")
print("Mapped orders:", len(orders))
print("Unique customers:", orders["customer_unique_id"].nunique())
# --------------------------------------------------
# 4. BUILD HISTORICAL CUSTOMER FEATURES
# --------------------------------------------------

historical_orders = orders[
    (orders["order_purchase_timestamp"] <= CUTOFF_DATE)
    & (orders["order_status"] == "delivered")
].copy()

customer_features = historical_orders.groupby(
    "customer_unique_id"
).agg(
    total_orders=("order_id", "nunique"),
    total_spent=("order_payment", "sum"),
    average_order_value=("order_payment", "mean"),
    first_purchase=("order_purchase_timestamp", "min"),
    last_purchase=("order_purchase_timestamp", "max"),
).reset_index()

customer_features["recency_days"] = (
    CUTOFF_DATE - customer_features["last_purchase"]
).dt.days

customer_features["customer_tenure_days"] = (
    customer_features["last_purchase"]
    - customer_features["first_purchase"]
).dt.days

customer_features["avg_days_between_orders"] = np.where(
    customer_features["total_orders"] > 1,
    customer_features["customer_tenure_days"]
    / (customer_features["total_orders"] - 1),
    0,
)

print("\nHistorical customer features created!")
print("Eligible customers:", len(customer_features))
print("\nFeature preview:")
print(customer_features.head())

# --------------------------------------------------
# 5. BUILD FUTURE CHURN LABELS
# --------------------------------------------------

future_orders = orders[
    (orders["order_purchase_timestamp"] > CUTOFF_DATE)
    & (orders["order_purchase_timestamp"] <= OBSERVATION_END)
    & (orders["order_status"] == "delivered")
].copy()

future_activity = future_orders.groupby(
    "customer_unique_id"
).agg(
    future_orders=("order_id", "nunique")
).reset_index()

customer_features = customer_features.merge(
    future_activity,
    on="customer_unique_id",
    how="left",
)

customer_features["future_orders"] = (
    customer_features["future_orders"].fillna(0).astype(int)
)

# 1 = No delivered purchase in the next 90 days
# 0 = At least one delivered purchase in the next 90 days

customer_features["churn"] = (
    customer_features["future_orders"] == 0
).astype(int)

print("\nChurn labels created!")

print("\nChurn distribution:")
print(customer_features["churn"].value_counts())

print("\nChurn percentage:")
print(
    customer_features["churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nCustomers with 2+ historical orders:")
print(
    (customer_features["total_orders"] >= 2).sum()
)
# --------------------------------------------------
# 6. REPEAT-CUSTOMER CHURN ANALYSIS
# --------------------------------------------------

repeat_customers = customer_features[
    customer_features["total_orders"] >= 2
].copy()

print("\nREPEAT-CUSTOMER CHURN ANALYSIS")
print("Total repeat customers:", len(repeat_customers))

print("\nChurn distribution:")
print(repeat_customers["churn"].value_counts())

print("\nChurn percentage:")
print(
    repeat_customers["churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nRepeat customer summary:")
print(
    repeat_customers[
        ["total_orders", "recency_days", "total_spent", "churn"]
    ].describe()
)
# --------------------------------------------------
# 7. REPEAT CUSTOMER BEHAVIOR ANALYSIS
# --------------------------------------------------

print("\nREPEAT CUSTOMER ORDER FREQUENCY")

print(
    repeat_customers["total_orders"]
    .value_counts()
    .sort_index()
)

print("\nRECENCY DISTRIBUTION")

print(
    pd.cut(
        repeat_customers["recency_days"],
        bins=[-1, 30, 60, 90, 180, 365, float("inf")],
        labels=[
            "0-30 days",
            "31-60 days",
            "61-90 days",
            "91-180 days",
            "181-365 days",
            "365+ days",
        ],
    ).value_counts().sort_index()
)
# --------------------------------------------------
# 8. OBSERVATION WINDOW ANALYSIS
# --------------------------------------------------

print("\nOBSERVATION WINDOW ANALYSIS")

for days in [90, 120, 150, 180]:

    window_end = CUTOFF_DATE + pd.Timedelta(days=days)

    window_orders = orders[
        (orders["order_purchase_timestamp"] > CUTOFF_DATE)
        & (orders["order_purchase_timestamp"] <= window_end)
        & (orders["order_status"] == "delivered")
    ]

    active_ids = set(window_orders["customer_unique_id"])

    retained = repeat_customers[
        repeat_customers["customer_unique_id"].isin(active_ids)
    ]

    churned_count = len(repeat_customers) - len(retained)

    print(f"\n{days}-day window:")
    print("Retained customers:", len(retained))
    print("Inactive customers:", churned_count)
    
    
# --------------------------------------------------
# 9. RECENTLY ACTIVE REPEAT CUSTOMER COHORT
# --------------------------------------------------

active_repeat_customers = repeat_customers[
    (repeat_customers["total_orders"] >= 2)
    & (repeat_customers["recency_days"] <= 180)
].copy()

print("\nRECENTLY ACTIVE REPEAT CUSTOMERS")

print("Total customers:", len(active_repeat_customers))

print("\nChurn distribution:")
print(active_repeat_customers["churn"].value_counts())

print("\nChurn percentage:")
print(
    active_repeat_customers["churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# --------------------------------------------------
# 10. SAVE CHURN COHORT DATASET
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cohort_file = OUTPUT_DIR / "customer_churn_cohort.csv"

active_repeat_customers.to_csv(
    cohort_file,
    index=False,
)

print("\nChurn cohort dataset saved!")
print("File:", cohort_file)
print("Total records:", len(active_repeat_customers))
print("Features:", active_repeat_customers.columns.tolist())