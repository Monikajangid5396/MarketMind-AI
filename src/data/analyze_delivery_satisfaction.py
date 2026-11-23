
import pandas as pd
from pathlib import Path

orders = pd.read_csv(
    "data/raw/olist_orders_dataset.csv"
)

reviews = pd.read_csv(
    "data/raw/olist_order_reviews_dataset.csv"
)

print("\nDELIVERY PERFORMANCE VS CUSTOMER SATISFACTION")
print("=" * 65)

# Select required columns
orders = orders[
    [
        "order_id",
        "order_status",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]
]

# Merge orders with reviews
df = orders.merge(
    reviews[["order_id", "review_score"]],
    on="order_id",
    how="inner"
)

# Convert date columns
date_columns = [
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")

# Keep only delivered orders with valid dates
df = df[
    (df["order_status"] == "delivered") &
    df["order_delivered_customer_date"].notna() &
    df["order_estimated_delivery_date"].notna()
].copy()

# Calculate delivery delay in days
df["delivery_delay_days"] = (
    df["order_delivered_customer_date"] -
    df["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

# Classify delivery performance
df["delivery_status"] = df[
    "delivery_delay_days"
].apply(
    lambda x: "Late" if x > 0 else "On Time / Early"
)

print("\nTotal valid delivered review records:", len(df))

print("\nDelivery Status Distribution:")
print(df["delivery_status"].value_counts())

print("\nAverage Review Score by Delivery Status:")
print(
    df.groupby("delivery_status")["review_score"]
    .agg(["count", "mean"])
    .round(2)
)

print("\nAverage Delivery Delay (Days):")
print(round(df["delivery_delay_days"].mean(), 2))

# Save analysis
output_dir = Path("reports/analysis")
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_dir / "delivery_satisfaction_analysis.csv",
    index=False
)

print("\nAnalysis completed successfully!")
