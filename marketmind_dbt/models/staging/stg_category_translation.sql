SELECT
    NULLIF(TRIM(product_category_name), '') AS product_category_name,
    NULLIF(TRIM(product_category_name_english), '') AS product_category_name_english
FROM {{ source('olist', 'product_category_name_translation') }}
WHERE NULLIF(TRIM(product_category_name), '') IS NOT NULL
  AND NULLIF(TRIM(product_category_name_english), '') IS NOT NULL