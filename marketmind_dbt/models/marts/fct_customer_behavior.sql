
{{ config(materialized='table') }}

WITH customer_orders AS (

    SELECT
        customer_unique_id,

        COUNT(DISTINCT order_id) AS total_orders,

        SUM(total_payment) AS total_spent,

        ROUND(AVG(total_payment)::numeric, 2)
            AS average_order_value,

        MIN(order_purchase_timestamp) AS first_purchase_date,

        MAX(order_purchase_timestamp) AS last_purchase_date

    FROM {{ ref('fct_sales') }}

    WHERE customer_unique_id IS NOT NULL

    GROUP BY customer_unique_id

)

SELECT
    customer_unique_id,
    total_orders,
    total_spent,
    average_order_value,

    first_purchase_date,
    last_purchase_date,

    CASE
        WHEN total_orders = 1 THEN 'One-Time Customer'
        WHEN total_orders BETWEEN 2 AND 4 THEN 'Repeat Customer'
        ELSE 'Frequent Customer'
    END AS customer_type,

    CASE
        WHEN total_orders > 1
        THEN ROUND(
            (
                EXTRACT(EPOCH FROM (
                    last_purchase_date - first_purchase_date
                )) / 86400.0
            ) / (total_orders - 1),
            2
        )
        ELSE NULL
    END AS avg_days_between_orders

FROM customer_orders
