
import pandas as pd

df = pd.read_csv(
    "data/raw/olist_order_reviews_dataset.csv"
)

print("\nCUSTOMER REVIEW SCORE ANALYSIS")
print("=" * 60)

print("\nReview Score Distribution:")

score_counts = (
    df["review_score"]
    .value_counts()
    .sort_index()
)

print(score_counts)

print("\nReview Score Percentages:")

score_percentages = (
    df["review_score"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

print(score_percentages.round(2))

print("\nAverage Review Score:")
print(round(df["review_score"].mean(), 2))

print("\nMedian Review Score:")
print(df["review_score"].median())

print("\nMissing Review Scores:")
print(df["review_score"].isna().sum())

print("\nTotal Review Records:")
print(len(df))

# Save distribution report
report = pd.DataFrame({
    "Review Score": score_counts.index,
    "Review Count": score_counts.values,
    "Percentage": score_percentages.values
})

report.to_csv(
    "reports/analysis/review_score_distribution.csv",
    index=False
)

print("\nReview score analysis completed!")
