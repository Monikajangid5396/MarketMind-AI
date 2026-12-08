from dashboard.db import get_data

query = """
SELECT
    column_name,
    data_type
FROM information_schema.columns
WHERE table_schema = 'dbt_dev'
AND table_name = 'fct_customer_behavior'
ORDER BY ordinal_position;
"""

result = get_data(query)

print("\nCUSTOMER BEHAVIOR TABLE SCHEMA:\n")
print(result.to_string(index=False))