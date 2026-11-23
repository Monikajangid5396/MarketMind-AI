
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "reports/analysis/delivery_satisfaction_analysis.csv"
)

summary = (
    df.groupby("delivery_status")["review_score"]
    .mean()
    .reindex(["On Time / Early", "Late"])
)

output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(9, 6))

bars = plt.bar(
    summary.index,
    summary.values
)

plt.title(
    "Delivery Performance vs Customer Satisfaction",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Delivery Status")
plt.ylabel("Average Review Score (1-5)")
plt.ylim(0, 5)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.08,
        f"{height:.2f}",
        ha="center",
        fontsize=12
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    output_dir / "delivery_satisfaction.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nDelivery satisfaction chart saved!")
