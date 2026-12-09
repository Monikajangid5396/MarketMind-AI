

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from dashboard.db import get_data

query = """
SELECT
    DATE_TRUNC('month', order_purchase_timestamp)::date AS month,
    COUNT(DISTINCT order_id) AS total_orders,
    SUM(total_payment) AS monthly_revenue
FROM dbt_dev.fct_sales
WHERE order_purchase_timestamp >= '2016-09-01'
  AND order_purchase_timestamp < '2018-09-01'
GROUP BY 1
ORDER BY 1;
"""

df = get_data(query)

df["month"] = pd.to_datetime(df["month"])

df = (
    df.set_index("month")
    .asfreq("MS")
    .reset_index()
)

df[["total_orders", "monthly_revenue"]] = (
    df[["total_orders", "monthly_revenue"]].fillna(0)
)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset shape:", df.shape)
print(df.to_string(index=False))

output_path = PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"

df.to_csv(output_path, index=False)

print("\nFinal training dataset saved:", output_path)