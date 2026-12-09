
from dashboard.db import get_data

query = """
SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'dbt_dev'
AND table_name = 'fct_sales'
ORDER BY ordinal_position;
"""

result = get_data(query)
print(result.to_string(index=False))
