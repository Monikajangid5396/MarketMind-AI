CREATE TABLE IF NOT EXISTS staging.stg_customers AS
SELECT
    NULLIF(TRIM(customer_id), '') AS customer_id,
    NULLIF(TRIM(customer_unique_id), '') AS customer_unique_id,
    NULLIF(TRIM(customer_zip_code_prefix), '')::INTEGER AS customer_zip_code_prefix,
    NULLIF(TRIM(customer_city), '') AS customer_city,
    UPPER(NULLIF(TRIM(customer_state), '')) AS customer_state
FROM raw.olist_customers_dataset
WHERE NULLIF(TRIM(customer_id), '') IS NOT NULL;

ALTER TABLE staging.stg_customers
ADD PRIMARY KEY (customer_id);
