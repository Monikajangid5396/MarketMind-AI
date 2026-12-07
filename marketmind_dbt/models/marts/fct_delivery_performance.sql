
{{ config(materialized='table') }}

SELECT
    order_id,
    customer_unique_id,
    order_status,

    order_purchase_timestamp,
    order_delivered_customer_date,
    order_estimated_delivery_date,

    CASE
        WHEN order_delivered_customer_date IS NOT NULL
        THEN ROUND(
            (
                EXTRACT(EPOCH FROM (
                    order_delivered_customer_date
                    - order_purchase_timestamp
                )) / 86400.0
            )::numeric,
            2
        )
        ELSE NULL
    END AS actual_delivery_days,

    CASE
        WHEN delivery_delay_days IS NOT NULL
        THEN delivery_delay_days
        ELSE NULL
    END AS delivery_delay_days,

    CASE
        WHEN order_delivered_customer_date IS NULL
            THEN 'Not Delivered'
        WHEN delivery_delay_days > 0
            THEN 'Late'
        WHEN delivery_delay_days < 0
            THEN 'Early'
        ELSE 'On Time'
    END AS delivery_status

FROM {{ ref('fct_sales') }}
