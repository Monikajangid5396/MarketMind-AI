{{ config(materialized='table') }}

SELECT
    customer_unique_id,

    MAX(customer_city) AS customer_city,
    MAX(customer_state) AS customer_state,

    COUNT(DISTINCT order_id) AS total_orders,

    SUM(total_payment) AS total_spent,

    ROUND(
        SUM(total_payment) / NULLIF(COUNT(DISTINCT order_id), 0),
        2
    ) AS average_order_value,

    COUNT(DISTINCT CASE
        WHEN order_status = 'delivered' THEN order_id
    END) AS delivered_orders,

    COUNT(DISTINCT CASE
        WHEN order_status = 'canceled' THEN order_id
    END) AS cancelled_orders

FROM {{ ref('int_orders_enriched') }}

GROUP BY customer_unique_id
