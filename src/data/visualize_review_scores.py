
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "data/raw/olist_order_reviews_dataset.csv"
)

score_counts = (
    df["review_score"]
    .value_counts()
    .sort_index()
)

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Create bar chart
plt.figure(figsize=(10, 6))

bars = plt.bar(
    score_counts.index.astype(str),
    score_counts.values
)

plt.title(
    "Customer Review Score Distribution",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Review Score (Stars)", fontsize=12)
plt.ylabel("Number of Reviews", fontsize=12)

plt.grid(axis="y", linestyle="--", alpha=0.4)

# Add values above bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    output_dir / "review_score_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nChart saved successfully!")
print("Location: reports/figures/review_score_distribution.png")
