CREATE TABLE IF NOT EXISTS staging.stg_category_translation AS
SELECT
    NULLIF(TRIM(product_category_name), '') AS product_category_name,
    NULLIF(TRIM(product_category_name_english), '') AS product_category_name_english
FROM raw.product_category_name_translation
WHERE NULLIF(TRIM(product_category_name), '') IS NOT NULL
  AND NULLIF(TRIM(product_category_name_english), '') IS NOT NULL;

ALTER TABLE staging.stg_category_translation
ADD PRIMARY KEY (product_category_name);