
{{ config(materialized='table') }}

WITH order_items AS (

    SELECT
        order_id,
        COUNT(*) AS total_items,
        SUM(price) AS total_product_value,
        SUM(freight_value) AS total_freight_value

    FROM {{ ref('int_order_items_enriched') }}
    GROUP BY order_id

),

sales AS (

    SELECT
        o.order_id,
        o.customer_id,
        o.customer_unique_id,
        o.order_status,
        o.order_purchase_timestamp,
        o.order_delivered_customer_date,
        o.order_estimated_delivery_date,

        COALESCE(oi.total_items, 0) AS total_items,
        COALESCE(oi.total_product_value, 0) AS total_product_value,
        COALESCE(oi.total_freight_value, 0) AS total_freight_value,

        COALESCE(o.total_payment, 0) AS total_payment,

        CASE
            WHEN o.order_delivered_customer_date IS NOT NULL
             AND o.order_estimated_delivery_date IS NOT NULL
            THEN (
                o.order_delivered_customer_date::date
                - o.order_estimated_delivery_date::date
            )
            ELSE NULL
        END AS delivery_delay_days

    FROM {{ ref('int_orders_enriched') }} o

    LEFT JOIN order_items oi
        ON o.order_id = oi.order_id

)

SELECT *
FROM sales
