
{{ config(materialized='table') }}

SELECT
    product_id,

    MAX(product_category_name) AS product_category_name,

    MAX(product_weight_g) AS product_weight_g,
    MAX(product_length_cm) AS product_length_cm,
    MAX(product_height_cm) AS product_height_cm,
    MAX(product_width_cm) AS product_width_cm,

    COUNT(*) AS total_units_sold,

    SUM(price) AS total_sales_value,

    ROUND(AVG(price)::numeric, 2) AS average_selling_price,

    SUM(freight_value) AS total_freight_value

FROM {{ ref('int_order_items_enriched') }}

GROUP BY product_id
