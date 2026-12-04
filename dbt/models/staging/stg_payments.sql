CREATE TABLE IF NOT EXISTS staging.stg_payments AS
SELECT
    NULLIF(TRIM(order_id), '') AS order_id,
    NULLIF(TRIM(payment_sequential), '')::INTEGER AS payment_sequential,
    NULLIF(TRIM(payment_type), '') AS payment_type,
    NULLIF(TRIM(payment_installments), '')::INTEGER AS payment_installments,
    NULLIF(TRIM(payment_value), '')::NUMERIC(12,2) AS payment_value
FROM raw.olist_order_payments_dataset
WHERE NULLIF(TRIM(order_id), '') IS NOT NULL
  AND NULLIF(TRIM(payment_sequential), '') IS NOT NULL;

ALTER TABLE staging.stg_payments
ADD PRIMARY KEY (order_id, payment_sequential);
