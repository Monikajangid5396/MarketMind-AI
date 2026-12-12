from pathlib import Path
import numpy as np
import pandas as pd
#-----------------------------------------------------
# 1. CONFIGURATION
#-----------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "reports" / "analysis"

RANDOM_STATE = 42
print("Customer Purchase Behavior Analysis")
print("Configuration Loaded!")


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

orders = pd.read_csv(
    DATA_DIR / "olist_orders_dataset.csv"
)

customers = pd.read_csv(
    DATA_DIR / "olist_customers_dataset.csv"
)

payments = pd.read_csv(
    DATA_DIR / "olist_order_payments_dataset.csv"
)

orders["order_purchase_timestamp"] = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce",
)

payments["payment_value"] = pd.to_numeric(
    payments["payment_value"],
    errors="coerce",
)

print("\nDatasets loaded successfully!")
print("Orders:", orders.shape)
print("Customers:", customers.shape)
print("Payments:", payments.shape)

# --------------------------------------------------
# 3. CUSTOMER MAPPING & PAYMENT AGGREGATION
# --------------------------------------------------

orders = orders.merge(
    customers[["customer_id", "customer_unique_id"]],
    on="customer_id",
    how="inner",
    validate="many_to_one",
)

payment_summary = (
    payments.groupby("order_id")
    .agg(
        order_revenue=("payment_value", "sum")
    )
    .reset_index()
)

orders = orders.merge(
    payment_summary,
    on="order_id",
    how="left",
    validate="one_to_one",
)

orders["order_revenue"] = (
    orders["order_revenue"].fillna(0)
)

print("\nCustomer mapping completed!")
print("Mapped orders:", len(orders))
print(
    "Unique customers:",
    orders["customer_unique_id"].nunique()
)
print(
    "Total revenue:",
    round(orders["order_revenue"].sum(), 2)
)

# --------------------------------------------------
# 4. FILTER VALID DELIVERED ORDERS
# --------------------------------------------------

delivered_orders = orders[
    (orders["order_status"] == "delivered")
    & (orders["order_purchase_timestamp"].notna())
].copy()

print("\nDelivered orders filtered!")
print("Total delivered orders:", len(delivered_orders))
print(
    "Unique delivered customers:",
    delivered_orders["customer_unique_id"].nunique()
)

print(
    "Analysis date range:",
    delivered_orders["order_purchase_timestamp"].min(),
    "to",
    delivered_orders["order_purchase_timestamp"].max(),
)

# --------------------------------------------------
# 5. CUSTOMER PURCHASE FREQUENCY
# --------------------------------------------------

customer_summary = (
    delivered_orders.groupby("customer_unique_id")
    .agg(
        total_orders=("order_id", "nunique"),
        total_revenue=("order_revenue", "sum"),
        average_order_value=("order_revenue", "mean"),
    )
    .reset_index()
)

customer_summary["customer_type"] = np.where(
    customer_summary["total_orders"] == 1,
    "One-time Customer",
    "Repeat Customer",
)

print("\nCUSTOMER PURCHASE FREQUENCY")
print(
    customer_summary["customer_type"]
    .value_counts()
)

print("\nCustomer summary preview:")
print(customer_summary.head())

print("\nTotal customers:", len(customer_summary))

# --------------------------------------------------
# 6. REVENUE CONTRIBUTION BY CUSTOMER TYPE
# --------------------------------------------------

revenue_by_customer_type = (
    customer_summary.groupby("customer_type")
    .agg(
        total_customers=("customer_unique_id", "count"),
        total_revenue=("total_revenue", "sum"),
        average_customer_revenue=("total_revenue", "mean"),
        average_orders=("total_orders", "mean"),
    )
    .reset_index()
)

total_business_revenue = revenue_by_customer_type[
    "total_revenue"
].sum()

revenue_by_customer_type["revenue_contribution_pct"] = (
    revenue_by_customer_type["total_revenue"]
    / total_business_revenue * 100
).round(2)

print("\nREVENUE CONTRIBUTION BY CUSTOMER TYPE")
print(
    revenue_by_customer_type.to_string(index=False)
)


# --------------------------------------------------
# 7. AVERAGE ORDER VALUE COMPARISON
# --------------------------------------------------

aov_by_customer_type = (
    delivered_orders.merge(
        customer_summary[
            ["customer_unique_id", "customer_type"]
        ],
        on="customer_unique_id",
        how="inner",
        validate="many_to_one",
    )
    .groupby("customer_type")
    .agg(
        total_orders=("order_id", "nunique"),
        total_revenue=("order_revenue", "sum"),
        average_order_value=("order_revenue", "mean"),
        median_order_value=("order_revenue", "median"),
    )
    .reset_index()
)

print("\nORDER-WEIGHTED AVERAGE ORDER VALUE")
print(aov_by_customer_type.round(2).to_string(index=False))


# --------------------------------------------------
# 8. PURCHASE FREQUENCY DISTRIBUTION
# --------------------------------------------------

purchase_frequency = (
    customer_summary.groupby("total_orders")
    .agg(
        customer_count=("customer_unique_id", "count"),
        total_revenue=("total_revenue", "sum"),
    )
    .reset_index()
    .sort_values("total_orders")
)

purchase_frequency["customer_percentage"] = (
    purchase_frequency["customer_count"]
    / len(customer_summary) * 100
).round(2)

print("\nPURCHASE FREQUENCY DISTRIBUTION")
print(purchase_frequency.to_string(index=False))

# --------------------------------------------------
# 9. TOP CUSTOMER REVENUE ANALYSIS
# --------------------------------------------------

top_customers = customer_summary.sort_values(
    "total_revenue",
    ascending=False,
).head(20).copy()

top_customers["revenue_rank"] = range(
    1, len(top_customers) + 1
)

top_20_revenue = top_customers["total_revenue"].sum()

top_20_revenue_pct = (
    top_20_revenue / total_business_revenue * 100
)

print("\nTOP 20 CUSTOMERS")
print(
    top_customers[
        [
            "revenue_rank",
            "customer_unique_id",
            "total_orders",
            "total_revenue",
        ]
    ].to_string(index=False)
)

print("\nTop 20 customer revenue:", round(top_20_revenue, 2))
print("Top 20 revenue contribution:", round(top_20_revenue_pct, 2), "%")

# --------------------------------------------------
# 10. DATA QUALITY VALIDATION
# --------------------------------------------------

print("\nDATA QUALITY VALIDATION")

assert customer_summary["customer_unique_id"].is_unique
assert customer_summary["total_orders"].sum() == len(delivered_orders)

assert np.isclose(
    customer_summary["total_revenue"].sum(),
    delivered_orders["order_revenue"].sum(),
)

assert revenue_by_customer_type["total_customers"].sum() == len(customer_summary)

assert np.isclose(
    revenue_by_customer_type["revenue_contribution_pct"].sum(),
    100.0,
    atol=0.02,
)

print("Unique customer check: PASSED")
print("Delivered order reconciliation: PASSED")
print("Revenue reconciliation: PASSED")
print("Customer count reconciliation: PASSED")
print("Revenue percentage check: PASSED")

# --------------------------------------------------
# 11. SAVE ANALYSIS REPORTS
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

customer_summary.to_csv(
    OUTPUT_DIR / "customer_purchase_summary.csv",
    index=False,
)

revenue_by_customer_type.to_csv(
    OUTPUT_DIR / "customer_revenue_contribution.csv",
    index=False,
)

aov_by_customer_type.to_csv(
    OUTPUT_DIR / "customer_aov_comparison.csv",
    index=False,
)

purchase_frequency.to_csv(
    OUTPUT_DIR / "customer_purchase_frequency.csv",
    index=False,
)

top_customers.to_csv(
    OUTPUT_DIR / "top_20_customers.csv",
    index=False,
)

print("\nAll customer purchase analysis reports saved!")
print("Output directory:", OUTPUT_DIR)
