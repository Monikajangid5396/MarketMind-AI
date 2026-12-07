{{ config(materialized='view') }}

WITH payment_summary AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment,
        COUNT(*) AS payment_count,
        MAX(payment_type) AS primary_payment_type
    FROM {{ ref('stg_payments') }}
    GROUP BY order_id
)

SELECT
    o.order_id,
    o.customer_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_carrier_date,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    c.customer_unique_id,
    c.customer_city,
    c.customer_state,
    COALESCE(p.total_payment, 0) AS total_payment,
    COALESCE(p.payment_count, 0) AS payment_count,
    p.primary_payment_type

FROM {{ ref('stg_orders') }} o

LEFT JOIN {{ ref('stg_customers') }} c
    ON o.customer_id = c.customer_id

LEFT JOIN payment_summary p
    ON o.order_id = p.order_id
