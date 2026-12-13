
import pandas as pd
from pathlib import Path

# -----------------------------------
# 1. LOAD DATASETS
# -----------------------------------

orders = pd.read_csv("data/raw/olist_orders_dataset.csv")
customers = pd.read_csv("data/raw/olist_customers_dataset.csv")
payments = pd.read_csv("data/raw/olist_order_payments_dataset.csv")

print("Datasets loaded successfully!")

# -----------------------------------
# 2. DATA CLEANING
# -----------------------------------

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce"
)

# Keep only delivered orders with valid purchase dates
orders = orders[
    (orders["order_status"] == "delivered")
    & (orders["order_purchase_timestamp"].notna())
].copy()

# -----------------------------------
# 3. MERGE DATASETS
# -----------------------------------

customer_orders = orders.merge(
    customers[["customer_id", "customer_unique_id"]],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

order_payments = payments.groupby("order_id", as_index=False).agg(
    monetary_value=("payment_value", "sum")
)

rfm_data = customer_orders.merge(
    order_payments,
    on="order_id",
    how="left",
    validate="one_to_one"
)

missing_payment_orders = rfm_data["monetary_value"].isna().sum()

rfm_data["monetary_value"] = rfm_data["monetary_value"].fillna(0)

print("Orders without payment records:", missing_payment_orders)

# -----------------------------------
# 4. CALCULATE RFM METRICS
# -----------------------------------

reference_date = (
    rfm_data["order_purchase_timestamp"].max()
    + pd.Timedelta(days=1)
)

customer_rfm = rfm_data.groupby("customer_unique_id").agg(
    last_purchase_date=("order_purchase_timestamp", "max"),
    frequency=("order_id", "nunique"),
    monetary=("monetary_value", "sum")
).reset_index()

customer_rfm["recency"] = (
    reference_date - customer_rfm["last_purchase_date"]
).dt.days

# -----------------------------------
# 5. FINAL RFM TABLE
# -----------------------------------

customer_rfm = customer_rfm[
    [
        "customer_unique_id",
        "recency",
        "frequency",
        "monetary"
    ]
]

customer_rfm["monetary"] = customer_rfm["monetary"].round(2)

# -----------------------------------
# 6. SAVE RESULTS
# -----------------------------------

output_path = Path("reports/analysis/customer_rfm.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

customer_rfm.to_csv(output_path, index=False)

# -----------------------------------
# 7. DISPLAY SUMMARY
# -----------------------------------

print("\nCUSTOMER RFM ANALYSIS")
print("---------------------")

print("Total Unique Customers:", len(customer_rfm))
print("Reference Date:", reference_date.date())

print("\nRFM Summary:")
print(customer_rfm[["recency", "frequency", "monetary"]].describe().round(2))

print("\nSample Customer RFM Records:")
print(customer_rfm.head(10).to_string(index=False))

print("\nRFM Analysis completed successfully!")
print("File saved at:", output_path)
