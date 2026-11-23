
import pandas as pd

df = pd.read_csv(
    "data/raw/olist_order_reviews_dataset.csv"
)

print("\nMULTIPLE REVIEWS PER ORDER ANALYSIS")
print("=" * 60)

# Find orders having multiple review records
multiple_reviews = df[
    df.duplicated(subset="order_id", keep=False)
].copy()

print("Total review records:", len(df))
print("Orders with multiple review records:",
      multiple_reviews["order_id"].nunique())

# Analyze review score variation per order
score_variation = (
    multiple_reviews.groupby("order_id")["review_score"]
    .nunique()
)

print("\nOrders with identical review scores:")
print((score_variation == 1).sum())

print("\nOrders with different review scores:")
print((score_variation > 1).sum())

# Show sample records
print("\nSample multiple-review orders:")
print(
    multiple_reviews.sort_values("order_id")
    .head(15)
    .to_string(index=False)
)

# Save investigation
multiple_reviews.to_csv(
    "reports/analysis/multiple_reviews_per_order.csv",
    index=False
)

print("\nAnalysis completed successfully!")
