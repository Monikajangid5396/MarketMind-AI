{{ config(materialized='table') }}

WITH order_payments AS (
    SELECT
        order_id,
        SUM(payment_value) AS order_total_payment
    FROM {{ ref('stg_payments') }}
    GROUP BY order_id
),

order_reviews AS (
    SELECT
        order_id,
        AVG(review_score)::NUMERIC(4,2) AS avg_order_review_score
    FROM {{ ref('stg_reviews') }}
    GROUP BY order_id
),

order_totals AS (
    SELECT
        order_id,
        SUM(price + freight_value) AS order_items_gross_total
    FROM {{ ref('int_order_items_enriched') }}
    GROUP BY order_id
),

seller_order_items AS (
    SELECT
        oi.seller_id,
        oi.order_id,
        COUNT(*) AS seller_items_count,
        SUM(oi.price) AS seller_product_value,
        SUM(oi.freight_value) AS seller_freight_value,
        SUM(oi.price + oi.freight_value) AS seller_gross_value,
        MAX(oi.product_category_name) AS sample_category
    FROM {{ ref('int_order_items_enriched') }} oi
    GROUP BY oi.seller_id, oi.order_id
)

SELECT
    soi.seller_id,
    s.seller_city,
    s.seller_state,
    soi.order_id,
    o.customer_unique_id,
    o.order_status,
    o.order_purchase_timestamp,
    DATE_TRUNC('month', o.order_purchase_timestamp)::DATE AS order_month,
    soi.seller_items_count,
    soi.seller_product_value,
    soi.seller_freight_value,
    soi.seller_gross_value,
    CASE
        WHEN ot.order_items_gross_total > 0 AND op.order_total_payment IS NOT NULL
        THEN ROUND(
            (soi.seller_gross_value / ot.order_items_gross_total) * op.order_total_payment,
            2
        )
        ELSE 0
    END AS allocated_payment_value,
    CASE
        WHEN o.order_status = 'delivered'
         AND o.order_delivered_customer_date IS NOT NULL
        THEN ROUND(
            (EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0)::NUMERIC,
            2
        )
        ELSE NULL
    END AS actual_delivery_days,
    CASE
        WHEN o.order_status = 'delivered'
         AND o.order_delivered_customer_date IS NOT NULL
         AND o.order_estimated_delivery_date IS NOT NULL
        THEN (o.order_delivered_customer_date::DATE - o.order_estimated_delivery_date::DATE)
        ELSE NULL
    END AS delivery_delay_days,
    CASE
        WHEN o.order_status = 'delivered'
         AND o.order_delivered_customer_date IS NOT NULL
         AND o.order_estimated_delivery_date IS NOT NULL
         AND o.order_delivered_customer_date::DATE > o.order_estimated_delivery_date::DATE
        THEN 1
        ELSE 0
    END AS is_late_delivery,
    CASE
        WHEN o.order_status IN ('canceled', 'unavailable') THEN 1
        ELSE 0
    END AS is_cancelled,
    r.avg_order_review_score,
    soi.sample_category
FROM seller_order_items soi
INNER JOIN {{ ref('int_orders_enriched') }} o
    ON soi.order_id = o.order_id
LEFT JOIN {{ ref('stg_sellers') }} s
    ON soi.seller_id = s.seller_id
LEFT JOIN order_totals ot
    ON soi.order_id = ot.order_id
LEFT JOIN order_payments op
    ON soi.order_id = op.order_id
LEFT JOIN order_reviews r
    ON soi.order_id = r.order_id
