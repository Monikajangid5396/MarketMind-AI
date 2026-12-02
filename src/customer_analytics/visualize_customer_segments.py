
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------
# 1. LOAD CUSTOMER SEGMENT DATA
# -----------------------------------

df = pd.read_csv("reports/analysis/customer_segmentation.csv")

print("Customer segmentation data loaded successfully!")

# -----------------------------------
# 2. PREPARE SUMMARY
# -----------------------------------

summary = (
    df.groupby("customer_segment")
    .agg(
        customer_count=("customer_unique_id", "count"),
        average_recency=("recency", "mean"),
        average_frequency=("frequency", "mean"),
        average_monetary=("monetary", "mean")
    )
    .round(2)
    .sort_values("customer_count", ascending=False)
)

output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# -----------------------------------
# 3. CUSTOMER DISTRIBUTION
# -----------------------------------

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary.reset_index(),
    x="customer_segment",
    y="customer_count"
)

plt.title("Customer Distribution by Segment", fontsize=16)
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    output_dir / "customer_segment_distribution.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 4. AVERAGE MONETARY VALUE
# -----------------------------------

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary.reset_index(),
    x="customer_segment",
    y="average_monetary"
)

plt.title("Average Customer Spending by Segment", fontsize=16)
plt.xlabel("Customer Segment")
plt.ylabel("Average Spending (BRL)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    output_dir / "average_spending_by_segment.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 5. AVERAGE RECENCY
# -----------------------------------

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary.reset_index(),
    x="customer_segment",
    y="average_recency"
)

plt.title("Average Recency by Customer Segment", fontsize=16)
plt.xlabel("Customer Segment")
plt.ylabel("Average Recency (Days)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    output_dir / "average_recency_by_segment.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 6. AVERAGE FREQUENCY
# -----------------------------------

plt.figure(figsize=(11, 6))

sns.barplot(
    data=summary.reset_index(),
    x="customer_segment",
    y="average_frequency"
)

plt.title("Average Purchase Frequency by Segment", fontsize=16)
plt.xlabel("Customer Segment")
plt.ylabel("Average Number of Orders")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    output_dir / "average_frequency_by_segment.png",
    dpi=300
)

plt.close()

# -----------------------------------
# 7. SAVE SUMMARY
# -----------------------------------

summary.to_csv(
    "reports/analysis/customer_segment_summary.csv"
)

print("\nAll Customer Segmentation Charts Created Successfully!")

print("Saved charts:")
print("- customer_segment_distribution.png")
print("- average_spending_by_segment.png")
print("- average_recency_by_segment.png")
print("- average_frequency_by_segment.png")
