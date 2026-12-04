CREATE TABLE IF NOT EXISTS staging.stg_order_items AS
SELECT
    NULLIF(TRIM(order_id), '') AS order_id,
    NULLIF(TRIM(order_item_id), '')::INTEGER AS order_item_id,
    NULLIF(TRIM(product_id), '') AS product_id,
    NULLIF(TRIM(seller_id), '') AS seller_id,
    NULLIF(TRIM(shipping_limit_date), '')::TIMESTAMP AS shipping_limit_date,
    NULLIF(TRIM(price), '')::NUMERIC(12,2) AS price,
    NULLIF(TRIM(freight_value), '')::NUMERIC(12,2) AS freight_value
FROM raw.olist_order_items_dataset
WHERE NULLIF(TRIM(order_id), '') IS NOT NULL
  AND NULLIF(TRIM(order_item_id), '') IS NOT NULL;

ALTER TABLE staging.stg_order_items
ADD PRIMARY KEY (order_id, order_item_id);
