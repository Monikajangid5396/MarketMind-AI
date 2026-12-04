SELECT
    review_id,
    order_id,
    NULLIF(TRIM(review_score), '')::INTEGER AS review_score,
    NULLIF(TRIM(review_comment_title), '') AS review_comment_title,
    NULLIF(TRIM(review_comment_message), '') AS review_comment_message,
    NULLIF(TRIM(review_creation_date), '')::TIMESTAMP AS review_creation_date,
    NULLIF(TRIM(review_answer_timestamp), '')::TIMESTAMP AS review_answer_timestamp
FROM {{ source('olist', 'olist_order_reviews_dataset') }}
WHERE review_id IS NOT NULL
  AND order_id IS NOT NULL
  AND NULLIF(TRIM(review_score), '') IS NOT NULL
  AND NULLIF(TRIM(review_score), '')::INTEGER BETWEEN 1 AND 5