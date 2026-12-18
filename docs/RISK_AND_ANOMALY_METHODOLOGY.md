# Merchant Operational Risk & Anomaly Detection Methodology

## 1. Operational Risk Indicator Framework (`src/merchant_analytics/risk_scoring.py`)

> **Important Scope Notice:** Olist does not provide confirmed fraud, chargeback, or AML labels. This model measures **operational risk indicators** (fulfillment reliability, cancellations, customer dissatisfaction, volatility, concentration, and contraction), never confirmed financial crime.

### Weighted Indicators (Total = 100 Points Before Credibility Adjustment)

| Indicator | Weight | Normalization Cap | Rationale |
|---|---:|---:|---|
| Cancellation Rate | 25% | 15% (`0.15`) | Canceled/unavailable orders reflect inventory failure or seller unreliability. |
| Delivery Delay Rate | 22% | 35% (`0.35`) | Late shipments relative to estimated delivery date erode marketplace trust. |
| Low Review Rate (`<= 2` stars) | 20% | 45% (`0.45`) | Direct buyer dissatisfaction signal. |
| Monthly Revenue Volatility (CV) | 13% | `2.00` | High month-to-month coefficient of variation indicates unstable operations. |
| Concentration Risk | 10% | `1.00` | `max(category_hhi, top_customer_revenue_share)` captures single-category or single-buyer dependency. |
| Performance Deterioration | 10% | `-60%` drop | Negative revenue growth between prior and recent active halves. |

### Small-Sample Safeguards

- Merchants with `< 3` orders are labeled **`Insufficient Data`** (`924` of `3,095` sellers) and excluded from numeric risk scoring.
- Merchants with `3` to `9` orders receive a **credibility dampening factor** `clip(total_orders / 10, 0.25, 1.0)` and are **capped at `Moderate`**, preventing a 1- or 2-order seller with one late shipment from receiving a `High` or `Critical` alert.
- Eligible merchants (`>= 10` orders) are also evaluated with an unsupervised `IsolationForest` (`RobustScaler`, `contamination=0.05`) as a secondary multivariate check (`80.49%` agreement on High/Critical tiers).

---

## 2. Anomaly Detection Methodology (`src/merchant_analytics/anomaly_detection.py`)

- Evaluates monthly merchant time series using **strictly prior-window baselines** (`months[0:t]` predicting `month[t]`, zero future leakage) for merchants with `>= 4` active months and `>= 5` monthly orders.
- Flags observations crossing **both** `|Z-score| >= 2.5` and **IQR fences** (`Q3 + 1.5*IQR` or `Q1 - 1.5*IQR`), with materiality guards (e.g., rate spikes `< 15%` ignored) across:
  - Order volume spikes/drops
  - Monthly product revenue anomalies
  - Cancellation rate spikes
  - Delivery delay rate spikes
  - Review score drops (`<= 3.2` stars)
  - Cumulative single-buyer revenue concentration (`>= 45%` across `>= 10` orders)
- Investigation statuses (`New`, `Under Review`, `Resolved`, `False Positive`) are persisted in SQLite with an immutable audit trail (`AnomalyWorkflowStore`).
