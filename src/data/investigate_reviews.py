
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/olist_order_reviews_dataset.csv")

df = pd.read_csv(file_path)

print("\nREVIEW DUPLICATE INVESTIGATION")
print("=" * 60)

print("Total records:", len(df))
print("Unique review IDs:", df["review_id"].nunique())

duplicates = df[
    df.duplicated(subset=["review_id"], keep=False)
].sort_values("review_id")

print("\nDuplicate review records:", len(duplicates))

print("\nDuplicate review ID groups:")
print(
    duplicates.groupby("review_id").size()
    .value_counts()
    .sort_index()
)

print("\nSample duplicate records:")
print(duplicates.head(10).to_string(index=False))

print("\nExact duplicate rows:", df.duplicated().sum())

print("\nOrders with multiple review records:",
      df["order_id"].duplicated().sum())

duplicates.to_csv(
    "reports/analysis/duplicate_reviews_investigation.csv",
    index=False
)

print("\nInvestigation report saved successfully!")
