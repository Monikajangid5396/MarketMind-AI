
import pandas as pd
import numpy as np
from pathlib import Path

orders = pd.read_csv("data/raw/olist_orders_dataset.csv")
reviews = pd.read_csv("data/raw/olist_order_reviews_dataset.csv")

orders["order_delivered_customer_date"] = pd.to_datetime(
    orders["order_delivered_customer_date"], errors="coerce"
)

orders["order_estimated_delivery_date"] = pd.to_datetime(
    orders["order_estimated_delivery_date"], errors="coerce"
)

order_reviews = (
    reviews.groupby("order_id")
    .agg(
        average_review_score=("review_score", "mean"),
        total_reviews=("review_score", "count")
    )
    .reset_index()
)

delivery_data = orders.merge(
    order_reviews,
    on="order_id",
    how="inner",
    validate="one_to_one"
)

delivery_data = delivery_data[
    (delivery_data["order_status"] == "delivered")
    & (delivery_data["order_delivered_customer_date"].notna())
    & (delivery_data["order_estimated_delivery_date"].notna())
    & (delivery_data["average_review_score"].notna())
].copy()

delivery_data["delivery_delay_days"] = (
    delivery_data["order_delivered_customer_date"]
    - delivery_data["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

delivery_data["delivery_status"] = np.where(
    delivery_data["delivery_delay_days"] > 0,
    "Late",
    "On Time / Early"
)

summary = (
    delivery_data.groupby("delivery_status")
    .agg(
        unique_orders=("order_id", "nunique"),
        average_review_score=("average_review_score", "mean"),
        average_delivery_delay=("delivery_delay_days", "mean")
    )
    .round(2)
)

output_path = Path("reports/analysis/order_level_delivery_satisfaction.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

delivery_data.to_csv(output_path, index=False)

print("\nUNIQUE ORDER LEVEL DELIVERY ANALYSIS")
print("------------------------------------")
print("Total Unique Orders:", delivery_data["order_id"].nunique())

print("\nDelivery Status Distribution:")
print(delivery_data["delivery_status"].value_counts())

print("\nAverage Review Score by Delivery Status:")
print(summary)

print("\nAnalysis saved successfully!")
print("Location:", output_path)
