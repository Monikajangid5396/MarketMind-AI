
{{ config(materialized='table') }}

SELECT
    customer_unique_id,
    customer_city,
    customer_state,
    total_orders,
    total_spent,
    average_order_value,
    delivered_orders,
    cancelled_orders,

    ROUND(
        100.0 * delivered_orders
        / NULLIF(total_orders, 0),
        2
    ) AS delivery_success_rate

FROM {{ ref('int_customer_metrics') }}
