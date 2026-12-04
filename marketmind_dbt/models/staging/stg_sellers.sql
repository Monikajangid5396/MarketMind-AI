SELECT
    seller_id,
    seller_zip_code_prefix,
    INITCAP(TRIM(seller_city)) AS seller_city,
    UPPER(TRIM(seller_state)) AS seller_state
FROM {{ source('olist', 'olist_sellers_dataset') }}
WHERE seller_id IS NOT NULL
  AND seller_zip_code_prefix IS NOT NULL