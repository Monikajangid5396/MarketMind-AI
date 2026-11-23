
import pandas as pd
from pathlib import Path

df = pd.read_csv(
    "data/raw/olist_order_reviews_dataset.csv"
)

print("\nDETAILED REVIEW DUPLICATE ANALYSIS")
print("=" * 65)

duplicate_ids = df[
    df.duplicated(subset="review_id", keep=False)
]

# Check whether duplicate review IDs have different order IDs
order_variation = (
    duplicate_ids.groupby("review_id")["order_id"]
    .nunique()
)

print("\nDuplicate IDs with multiple order IDs:")
print((order_variation > 1).sum())

print("\nDuplicate IDs with same order ID:")
print((order_variation == 1).sum())

# Check whether all review fields except order_id match
review_columns = [
    "review_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp"
]

field_variation = (
    duplicate_ids.groupby("review_id")[review_columns[1:]]
    .nunique(dropna=False)
)

identical_reviews = field_variation.eq(1).all(axis=1)

print("\nGroups with identical review content:")
print(identical_reviews.sum())

print("\nGroups with different review content:")
print((~identical_reviews).sum())

# Show examples where review content differs
different_ids = identical_reviews[
    ~identical_reviews
].index

different_records = duplicate_ids[
    duplicate_ids["review_id"].isin(different_ids)
]

print("\nExamples with different review content:")
print(different_records.head(10).to_string(index=False))

# Save detailed analysis
Path("reports/analysis").mkdir(
    parents=True, exist_ok=True
)

different_records.to_csv(
    "reports/analysis/reviews_with_conflicting_content.csv",
    index=False
)

print("\nAnalysis completed successfully!")
