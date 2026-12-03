
import pandas as pd
from pathlib import Path

# -----------------------------------
# 1. LOAD RFM DATA
# -----------------------------------

rfm = pd.read_csv("reports/analysis/customer_rfm.csv")

print("RFM dataset loaded successfully!")

# -----------------------------------
# 2. CALCULATE RFM SCORES
# -----------------------------------

# Recency: lower days = better score
rfm["R_score"] = pd.qcut(
    rfm["recency"].rank(method="first"),
    q=5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

# Frequency: business-based scoring
def calculate_frequency_score(frequency):

    if frequency == 1:
        return 1
    elif frequency == 2:
        return 2
    elif frequency <= 4:
        return 3
    elif frequency <= 6:
        return 4
    else:
        return 5

rfm["F_score"] = rfm["frequency"].apply(
    calculate_frequency_score
)

# Monetary: higher spending = better score
rfm["M_score"] = pd.qcut(
    rfm["monetary"].rank(method="first"),
    q=5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

# Combined RFM score
rfm["RFM_score"] = (
    rfm["R_score"].astype(str)
    + rfm["F_score"].astype(str)
    + rfm["M_score"].astype(str)
)

# -----------------------------------
# 3. CUSTOMER SEGMENTATION
# -----------------------------------

def segment_customer(row):

    r = row["R_score"]
    f = row["F_score"]
    m = row["M_score"]

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"

    elif r >= 3 and f >= 4:
        return "Loyal Customers"

    elif r >= 4 and f >= 2:
        return "Potential Loyalists"

    elif r <= 2 and f >= 3:
        return "At Risk"

    elif r <= 2 and f <= 2:
        return "Lost Customers"

    else:
        return "Need Attention"


rfm["customer_segment"] = rfm.apply(
    segment_customer,
    axis=1
)

# -----------------------------------
# 4. SEGMENT SUMMARY
# -----------------------------------

segment_summary = (
    rfm.groupby("customer_segment")
    .agg(
        customer_count=("customer_unique_id", "count"),
        average_recency=("recency", "mean"),
        average_frequency=("frequency", "mean"),
        average_monetary=("monetary", "mean")
    )
    .round(2)
    .sort_values("customer_count", ascending=False)
)

# -----------------------------------
# 5. SAVE RESULTS
# -----------------------------------

output_dir = Path("reports/analysis")
output_dir.mkdir(parents=True, exist_ok=True)

rfm.to_csv(
    output_dir / "customer_segmentation.csv",
    index=False
)

segment_summary.to_csv(
    output_dir / "customer_segment_summary.csv"
)

# -----------------------------------
# 6. DISPLAY RESULTS
# -----------------------------------

print("\nCUSTOMER SEGMENTATION SUMMARY")
print("--------------------------------")

print(segment_summary.to_string())

print("\nFREQUENCY SCORE DISTRIBUTION")
print(rfm["F_score"].value_counts().sort_index())

print("\nTotal Customers:", len(rfm))
print("Total Segments:", rfm["customer_segment"].nunique())

print("\nCustomer Segmentation completed successfully!")
print("Files saved:")
print("- reports/analysis/customer_segmentation.csv")
print("- reports/analysis/customer_segment_summary.csv")
