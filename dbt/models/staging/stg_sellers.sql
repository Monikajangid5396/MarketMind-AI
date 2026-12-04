CREATE TABLE IF NOT EXISTS staging.stg_sellers AS
SELECT
    NULLIF(TRIM(seller_id), '') AS seller_id,
    NULLIF(TRIM(seller_zip_code_prefix), '') AS seller_zip_code_prefix,
    NULLIF(TRIM(seller_city), '') AS seller_city,
    UPPER(NULLIF(TRIM(seller_state), '')) AS seller_state
FROM raw.olist_sellers_dataset
WHERE NULLIF(TRIM(seller_id), '') IS NOT NULL;

ALTER TABLE staging.stg_sellers
ADD PRIMARY KEY (seller_id);
