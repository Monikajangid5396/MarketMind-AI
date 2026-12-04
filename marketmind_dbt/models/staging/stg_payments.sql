SELECT
    order_id,
    payment_sequential,
    NULLIF(TRIM(payment_type), '') AS payment_type,
    NULLIF(TRIM(payment_installments), '')::INTEGER AS payment_installments,
    NULLIF(TRIM(payment_value), '')::NUMERIC(12,2) AS payment_value
FROM {{ source('olist', 'olist_order_payments_dataset') }}
WHERE order_id IS NOT NULL
  AND NULLIF(TRIM(payment_sequential), '') IS NOT NULL
  AND NULLIF(TRIM(payment_value), '') IS NOT NULL