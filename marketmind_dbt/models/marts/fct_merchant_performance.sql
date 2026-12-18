{{ config(materialized='table') }}

WITH merchant_base AS (
    SELECT
        seller_id,
        MAX(seller_city) AS seller_city,
        MAX(seller_state) AS seller_state,
        COUNT(DISTINCT order_id) AS total_orders,
        COUNT(DISTINCT CASE WHEN order_status = 'delivered' THEN order_id END) AS delivered_orders,
        SUM(is_cancelled) AS cancelled_orders,
        SUM(seller_items_count) AS total_items_sold,
        ROUND(SUM(seller_product_value)::NUMERIC, 2) AS total_product_revenue,
        ROUND(SUM(seller_freight_value)::NUMERIC, 2) AS total_freight_value,
        ROUND(SUM(seller_gross_value)::NUMERIC, 2) AS total_gross_value,
        ROUND(SUM(allocated_payment_value)::NUMERIC, 2) AS total_allocated_payment,
        ROUND(AVG(seller_product_value)::NUMERIC, 2) AS avg_order_value,
        SUM(is_late_delivery) AS late_delivered_orders,
        ROUND(AVG(actual_delivery_days)::NUMERIC, 2) AS avg_delivery_days,
        ROUND(AVG(CASE WHEN is_late_delivery = 1 THEN delivery_delay_days END)::NUMERIC, 2) AS avg_late_delay_days,
        COUNT(avg_order_review_score) AS reviewed_orders,
        ROUND(AVG(avg_order_review_score)::NUMERIC, 2) AS avg_review_score,
        COUNT(*) FILTER (WHERE avg_order_review_score <= 2.0) AS low_review_orders,
        COUNT(DISTINCT customer_unique_id) AS unique_customers,
        COUNT(DISTINCT order_month) AS active_months,
        MIN(order_purchase_timestamp) AS first_order_date,
        MAX(order_purchase_timestamp) AS last_order_date
    FROM {{ ref('int_merchant_order_facts') }}
    GROUP BY seller_id
)

SELECT
    seller_id,
    seller_city,
    seller_state,
    total_orders,
    delivered_orders,
    cancelled_orders,
    total_items_sold,
    total_product_revenue,
    total_freight_value,
    total_gross_value,
    total_allocated_payment,
    avg_order_value,
    ROUND((100.0 * cancelled_orders / NULLIF(total_orders, 0))::NUMERIC, 2) AS cancellation_rate_pct,
    ROUND((100.0 * late_delivered_orders / NULLIF(delivered_orders, 0))::NUMERIC, 2) AS delivery_delay_rate_pct,
    avg_delivery_days,
    avg_late_delay_days,
    reviewed_orders,
    avg_review_score,
    ROUND((100.0 * low_review_orders / NULLIF(reviewed_orders, 0))::NUMERIC, 2) AS low_review_rate_pct,
    unique_customers,
    active_months,
    first_order_date,
    last_order_date
FROM merchant_base
