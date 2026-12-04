CREATE TABLE IF NOT EXISTS staging.stg_geolocation AS
SELECT
    NULLIF(TRIM(geolocation_zip_code_prefix), '') AS geolocation_zip_code_prefix,
    NULLIF(TRIM(geolocation_lat), '')::NUMERIC(12,8) AS geolocation_lat,
    NULLIF(TRIM(geolocation_lng), '')::NUMERIC(12,8) AS geolocation_lng,
    NULLIF(TRIM(geolocation_city), '') AS geolocation_city,
    UPPER(NULLIF(TRIM(geolocation_state), '')) AS geolocation_state
FROM raw.olist_geolocation_dataset
WHERE NULLIF(TRIM(geolocation_zip_code_prefix), '') IS NOT NULL
  AND NULLIF(TRIM(geolocation_lat), '') IS NOT NULL
  AND NULLIF(TRIM(geolocation_lng), '') IS NOT NULL;
