-- Least-privilege PostgreSQL setup for MarketMind AI Text-to-SQL & MCP
-- Run as a PostgreSQL superuser against the `marketmind_ai` database.
-- Replace placeholder passwords before executing in your environment.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'marketmind_readonly') THEN
        CREATE ROLE marketmind_readonly LOGIN PASSWORD 'CHANGE_ME_STRONG_READONLY_PASSWORD';
    END IF;
END
$$;

REVOKE ALL ON SCHEMA public FROM marketmind_readonly;
REVOKE ALL ON SCHEMA raw FROM marketmind_readonly;

GRANT USAGE ON SCHEMA dbt_dev TO marketmind_readonly;
GRANT SELECT ON
    dbt_dev.fct_sales,
    dbt_dev.dim_customers,
    dbt_dev.dim_products,
    dbt_dev.fct_customer_behavior,
    dbt_dev.fct_delivery_performance,
    dbt_dev.fct_merchant_performance,
    dbt_dev.fct_merchant_monthly
TO marketmind_readonly;

ALTER ROLE marketmind_readonly SET default_transaction_read_only = on;
ALTER ROLE marketmind_readonly SET statement_timeout = '5000';
