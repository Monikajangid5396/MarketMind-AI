{{ config(materialized='table') }}

SELECT
    seller_id,
    order_month,
    COUNT(DISTINCT order_id) AS monthly_orders,
    COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN order_id END) AS monthly_delivered_orders,
    SUM(is_cancelled) AS monthly_cancelled_orders,
    SUM(is_late_delivery) AS monthly_late_orders,
    SUM(seller_items_count) AS monthly_items_sold,
    ROUND(SUM(seller_product_value)::NUMERIC, 2) AS monthly_product_revenue,
    ROUND(SUM(seller_freight_value)::NUMERIC, 2) AS monthly_freight_value,
    ROUND(SUM(seller_gross_value)::NUMERIC, 2) AS monthly_gross_value,
    ROUND(SUM(allocated_payment_value)::NUMERIC, 2) AS monthly_allocated_payment,
    ROUND(AVG(avg_order_review_score)::NUMERIC, 2) AS monthly_avg_review_score,
    ROUND((100.0 * SUM(is_cancelled) / NULLIF(COUNT(DISTINCT order_id), 0))::NUMERIC, 2) AS monthly_cancellation_rate_pct,
    ROUND((100.0 * SUM(is_late_delivery) / NULLIF(COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN order_id END), 0))::NUMERIC, 2) AS monthly_delay_rate_pct
FROM {{ ref('int_merchant_order_facts') }}
WHERE order_month IS NOT NULL
GROUP BY seller_id, order_month
