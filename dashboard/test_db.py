
from db import test_connection, get_data

try:
    if test_connection():
        print("PostgreSQL connection successful!")

        result = get_data("""
            SELECT
                COUNT(DISTINCT order_id) AS total_orders,
                ROUND(SUM(total_product_value), 2) AS total_revenue,
                ROUND(AVG(total_product_value), 2) AS average_order_value
            FROM dbt_dev.fct_sales
        """)

        print("\nSales Summary:")
        print(result.to_string(index=False))

except Exception as e:
    print("Database test failed!")
    print(e)
