

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from dashboard.db import get_data

query = """
SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT order_id) AS unique_orders
FROM dbt_dev.stg_orders
WHERE order_purchase_timestamp >= '2016-11-01'
  AND order_purchase_timestamp < '2016-12-01';
"""

df = get_data(query)

print("\nNOVEMBER 2016 SOURCE DATA CHECK:\n")
print(df.to_string(index=False))

