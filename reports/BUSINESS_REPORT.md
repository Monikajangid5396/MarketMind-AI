# MarketMind AI — Enterprise Merchant Intelligence, Risk & Predictive Analytics Report

## 1. Business Problem

Marketplace platforms must simultaneously monitor seller commercial performance, fulfillment reliability, customer retention, and operational risk anomalies—while ensuring analytical AI assistants never fabricate figures or expose sensitive database access.

## 2. Dataset Overview

MarketMind AI analyzes the Brazilian Olist e-commerce dataset (`data/raw/`):
- **99,441** orders (`olist_orders_dataset.csv`), **98,666** unique orders with item records (`olist_order_items_dataset.csv`, 112,650 item rows), and **3,095** unique sellers (`olist_sellers_dataset.csv`).
- **96,096** unique customers (`customer_unique_id`).
- Time span for monthly revenue modeling: **24 months** (`2016-09` through `2018-08`).

## 3. Analytical Methodology

- **Anti-Join-Duplication Warehouse Design**: Order-level payments and reviews are aggregated to `order_id` before joining with `(seller_id, order_id)` item aggregates (`int_merchant_order_facts`). Multi-seller order payments are allocated proportionally by gross item share.
- **Financial Reconciliation**: Scorecard totals reconcile exactly to raw `order_items` (`R$13,591,643.70` product revenue, `R$2,251,909.54` freight value, **R$0.0000 difference**).

## 4. Merchant Insights (Actual Computed Values)

- **Active Merchants**: `3,095` sellers across Brazilian states.
- **Total Product Revenue**: `R$13,591,643.70`; **Total Freight Value**: `R$2,251,909.54`.
- **Distinct Financial Metrics**: Product revenue (`price`), freight (`freight_value`), and allocated payment are tracked separately. Unit cost/profit is unavailable in Olist.

## 5. Operational Risk Indicators

> *Operational risk scores measure fulfillment, cancellation, review, and concentration patterns; Olist contains no confirmed fraud or AML labels.*

- **Total Merchants Evaluated**: `3,095`
  - **Low Risk**: `1,564`
  - **Moderate Risk**: `566`
  - **High Risk**: `40`
  - **Critical Risk**: `1`
  - **Insufficient Data (<3 orders safeguard)**: `924`
- **Score Distribution**: Mean `20.85`, Median `20.29` (on 2,171 scored merchants).
- **Unsupervised Cross-Check**: `64` multivariate outliers flagged by Isolation Forest, with `80.49%` agreement on High/Critical deterministic tiers.

## 6. Anomaly Findings

- **1,541** statistical operational anomalies detected using strictly prior-window Z-score (`|z| >= 2.5`) + IQR fences and buyer concentration checks (`>= 45%` single-buyer revenue share on `>= 10` orders).
- Every alert includes baseline, observed deviation, explanation, recommended action, and persistent investigation status (`New`, `Under Review`, `Resolved`, `False Positive`).

## 7. Predictive Model & Forecasting Evaluation

### A. Monthly Revenue Forecasting (`src/forecasting/`)
Evaluated across **12 expanding-window 1-month-ahead CV folds** (`2017-09` to `2018-08`):
- **Moving Average**: CV MAE = `R$124,969.56` (best by MAE), CV RMSE = `R$168,503.05`
- **Holt Damped Trend**: CV MAE = `R$135,411.96`, CV RMSE = `R$167,564.74` (best by RMSE)
- **Naive Baseline**: CV MAE = `R$132,342.85`, CV RMSE = `R$182,068.66`
- **Holt Linear Trend**: CV MAE = `R$149,974.27`, CV RMSE = `R$184,174.35`
- **Linear Regression**: CV MAE = `R$162,744.88`, CV RMSE = `R$200,461.86`

### B. Order Delivery Delay Prediction (Chronological Split at `2018-05-05`)
- **Sample**: `72,352` train orders / `24,118` test orders (`4.42%` late rate in test).
- **Gradient Boosting**: `ROC-AUC = 0.6976`, `PR-AUC = 0.0823` (vs Majority Baseline `ROC-AUC = 0.5000`, `PR-AUC = 0.0442`).
- **Logistic Regression** (`class_weight='balanced'`): `ROC-AUC = 0.6303`, `PR-AUC = 0.0677`, `Recall = 0.6892`.
- **Random Forest**: `ROC-AUC = 0.5963`, `PR-AUC = 0.0642`.

### C. Merchant Operational Deterioration Prediction (Out-of-Time Cutoff `2018-04-01`)
- **Sample**: `589` train merchants / `721` test merchants (`51.04%` deterioration rate).
- **Random Forest**: `ROC-AUC = 0.5676`, `PR-AUC = 0.5579` (vs Majority Baseline `PR-AUC = 0.5104`).
- **Honest Assessment**: Predicting sudden merchant contractions from historical order counts/rates alone yields modest lift (`+0.068` ROC-AUC over baseline) because supplier stockouts and external catalog changes are unobserved.

## 8. Business Recommendations

- Generated **100** prioritized, evidence-backed recommendations (`src/recommendations/engine.py`) targeting late deliveries (`>=15%`), elevated cancellations (`>=5%`), low review scores (`<3.6` or `>=25%` `<=2`-star), single-category/single-buyer concentration, and unresolved anomalies.

## 9. Data Governance

- `5/5` core data quality & reconciliation assertions pass (`0.0000 R$` revenue/freight discrepancy, unique `seller_id` grain, non-negative revenues, bounded `[0, 1]` rates).
- Argon2id auth, RBAC, PII masking, SQLGlot read-only enforcement, and audit logging protect all analytical surfaces.

## 10. Limitations

1. Olist lacks confirmed fraud/AML labels and product cost/margin data.
2. Only 24 months of revenue history limit parametric forecast intervals.
3. Synthetic test fixtures are used strictly inside `tests/` and never mixed into production reporting outputs.
