SELECT
    order_id,
    order_item_id,
    product_id,
    seller_id,
    NULLIF(TRIM(shipping_limit_date), '')::TIMESTAMP AS shipping_limit_date,
    NULLIF(TRIM(price), '')::NUMERIC(12,2) AS price,
    NULLIF(TRIM(freight_value), '')::NUMERIC(12,2) AS freight_value
FROM {{ source('olist', 'olist_order_items_dataset') }}
WHERE order_id IS NOT NULL
  AND order_item_id IS NOT NULL
  AND product_id IS NOT NULL
  AND seller_id IS NOT NULL
  AND NULLIF(TRIM(price), '') IS NOT NULL
  AND NULLIF(TRIM(freight_value), '') IS NOT NULL