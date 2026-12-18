# MarketMind AI — Data Dictionary

## Core Warehouse & Analytics Tables (`dbt_dev` & `reports/analysis/`)

| Table / Artifact | Grain | Key Metrics & Semantics |
|---|---|---|
| `dbt_dev.fct_sales` | 1 row per `order_id` | `total_items`, `total_product_value` (merchandise sum), `total_freight_value`, `total_payment`, `delivery_delay_days`. |
| `dbt_dev.dim_customers` | 1 row per `customer_unique_id` | `total_orders`, `total_spent`, `average_order_value`, `delivery_success_rate`. Customer IDs masked in UI. |
| `dbt_dev.dim_products` | 1 row per `product_id` | `product_category_name`, `total_units_sold`, `total_sales_value`, `average_selling_price`, `total_freight_value`. |
| `dbt_dev.fct_customer_behavior` | 1 row per `customer_unique_id` | `customer_type` (`One-Time`, `Repeat`, `Frequent`), `first_purchase_date`, `last_purchase_date`, `avg_days_between_orders`. |
| `dbt_dev.fct_delivery_performance` | 1 row per `order_id` | `actual_delivery_days`, `delivery_delay_days`, `delivery_status` (`Early`, `On Time`, `Late`, `Not Delivered`). |
| `dbt_dev.int_merchant_order_facts` | 1 row per `(seller_id, order_id)` | Pre-aggregated order items joined to 1-row-per-order payment & review aggregates; computes `allocated_payment_value` proportionally. |
| `dbt_dev.fct_merchant_performance` / `merchant_scorecard.csv` | 1 row per `seller_id` | 3,095 sellers; distinguishes `total_product_revenue` (`SUM(price)`), `total_freight_value`, `total_gross_value`, `total_allocated_payment`, `cancellation_rate_pct`, `delivery_delay_rate_pct`, `avg_review_score`, `category_hhi`, `top_customer_revenue_share`. |
| `dbt_dev.fct_merchant_monthly` / `merchant_monthly_trends.csv` | 1 row per `(seller_id, order_month)` | Monthly order volume, product revenue, cancellation rate, late delivery rate, average review score. |
| `merchant_risk_scores.csv` | 1 row per `seller_id` | `operational_risk_score` (0–100), `risk_tier`, per-factor point contributions (`contrib_*`), `credibility_factor`, `isolation_forest_outlier`, `risk_explanation`. |
| `merchant_anomalies.csv` | 1 row per `(seller_id, period, metric)` | `anomaly_id`, `anomaly_type`, `observed_value`, `historical_baseline`, `deviation`, `z_score`, `severity`, `investigation_status`. |
| `merchant_recommendations.csv` | 1 row per `(seller_id, issue_category)` | `supporting_metric`, `measured_value`, `benchmark_threshold`, `business_impact`, `suggested_action`, `priority`, `expected_outcome`. |

## Financial Metric Distinctions

- **Product Revenue**: `SUM(order_items.price)` — sums to **R$13,591,643.70** across all 3,095 Olist sellers.
- **Freight Value**: `SUM(order_items.freight_value)` — sums to **R$2,251,909.54**.
- **Allocated Payment Value**: `(seller_gross_value / order_gross_total) * order_payment` — prevents multi-seller order payment inflation.
- **Profit / Margin**: **Not available** in Olist (no unit cost/COGS columns).
