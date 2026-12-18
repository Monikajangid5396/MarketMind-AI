# MarketMind AI — Enterprise Merchant Intelligence, Risk Analytics & GenAI Platform

MarketMind AI is an end-to-end data engineering, merchant business intelligence, operational risk scoring, anomaly detection, predictive analytics, and GenAI decision platform built on the Brazilian Olist e-commerce dataset.

---

## Architecture Overview

```mermaid
flowchart TB
    Raw["Olist Raw CSVs (9 datasets, 1.55M+ rows)"] --> ETL["Python ETL (src/etl/load_olist_data.py)"]
    ETL --> PG["PostgreSQL 17 (raw & dbt_dev schemas)"]
    PG --> DBT["dbt Core (marketmind_dbt: staging, intermediate, marts)"]
    Airflow["Apache Airflow 3 (marketmind_ai_pipeline)"] --> PG
    Airflow --> DBT
    Airflow --> MerchPipe["scripts/run_merchant_intelligence.py"]

    MerchPipe --> Merch["Merchant Analytics (src/merchant_analytics/features.py)"]
    Merch --> Risk["Operational Risk Scoring (risk_scoring.py)"]
    Merch --> Anom["Anomaly Detection & Audit Workflow (anomaly_detection.py)"]
    Merch --> Pred["Chronological ML & Forecasting (predictive.py + src/forecasting/)"]
    Risk --> Recs["Recommendation Engine (src/recommendations/)"]
    Anom --> Recs

    subgraph Security["Enterprise Security & Governance"]
        Auth["Argon2id Auth + Lockout + Session TTL"]
        RBAC["Backend RBAC (Admin / Analyst / Viewer)"]
        SQLGuard["SQLGlot AST Validator + Read-Only PG Role"]
        PII["PII Masking + Secret Redaction + Prompt Guard"]
    end

    subgraph GenAI["GenAI + RAG + MCP Layer"]
        LLM["LLM Router (Ollama -> Groq -> Offline Grounded)"]
        RAG["FAISS + FastEmbed/TF-IDF RAG"]
        MCP["Official MCPServer (stdio) + ClientSession"]
    end

    UI["Streamlit Enterprise Dashboard (dashboard/app.py + pages/)"] --> Security
    UI --> MerchPipe
    UI --> GenAI
    GenAI --> MCP
    MCP --> SQLGuard
    MCP --> RAG
```

---

## Core Capabilities

1. **Data Warehouse & Orchestration**:
   - PostgreSQL 17 + `marketmind_dbt` (`stg_*`, `int_*`, `fct_sales`, `dim_customers`, `dim_products`, `fct_customer_behavior`, `fct_delivery_performance`, `int_merchant_order_facts`, `fct_merchant_performance`, `fct_merchant_monthly`).
   - Apache Airflow 3 DAG (`airflow/dags/marketmind_ai_pipeline.py`) with retries, dbt run/test, merchant pipeline execution, and governance assertions.
2. **Automated Sales Forecasting (`src/forecasting/`)**:
   - Connects 12-fold expanding-window CV (`MAE` or `RMSE`) directly to 3/6/12-month future revenue forecasts across 5 models (`Moving Average`, `Naive Baseline`, `Holt Linear Trend`, `Holt Damped Trend`, `Linear Regression`), with manual override, CSV export, and explicit small-sample caveats.
3. **Merchant Intelligence, Risk & Anomalies (`src/merchant_analytics/`)**:
   - Scorecard for all **3,095 Olist sellers** across **98,666 unique item orders**, reconciling to **R$13,591,643.70** product revenue and **R$2,251,909.54** freight with **R$0.0000** join-duplication discrepancy.
   - Explainable 0–100 Operational Risk Indicator Score + Isolation Forest multivariate outlier check + `<3` / `<10` order small-merchant protection (`924` protected as `Insufficient Data`).
   - Statistical Anomaly Detection (prior-window Z-score + IQR fences) with SQLite-persisted investigation workflow (`New`, `Under Review`, `Resolved`, `False Positive`) and audit trail.
4. **Predictive Analytics & Business Recommendations**:
   - Leak-free chronological evaluation of **Order Delivery Delay Prediction** (72,352 train / 24,118 test; Gradient Boosting ROC-AUC `0.6976`) and **Merchant Operational Deterioration Prediction** (589 train / 721 test; Random Forest ROC-AUC `0.5676`).
   - Evidence-backed recommendation engine (`src/recommendations/`).
5. **GenAI Assistant, RAG, Secure Text-to-SQL & MCP**:
   - Local-first LLM router (`Ollama` -> optional `Groq` -> deterministic `OfflineGroundedProvider`).
   - FAISS RAG over project docs and dbt metadata with role-based chunk access and prompt-injection defense.
   - `sqlglot` AST Text-to-SQL validator enforcing single `SELECT`, table/column allowlists, max row limits, read-only PG role support (`database/setup_readonly_role.sql`), and audit logging.
   - Official `mcp` 2.x `MCPServer` + `ClientSession` stdio integration exposing 10 typed BI/risk/RAG/SQL tools.
6. **Enterprise Security (`src/security/`)**:
   - Argon2id authentication, 5-attempt lockout, 60-minute session expiration, backend RBAC (`Admin`, `Analyst`, `Viewer`), PII masking on customer IDs, secret redaction, and immutable security audit logs.

---

## Setup & Execution

### 1. Environment & Dependencies

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your PostgreSQL and optional LLM settings
```

### 2. PostgreSQL & Least-Privilege Read-Only Role

Run ETL and dbt (when PostgreSQL 17 is running):

```powershell
python src/etl/load_olist_data.py
dbt run --project-dir marketmind_dbt --profiles-dir airflow/dbt_profiles
dbt test --project-dir marketmind_dbt --profiles-dir airflow/dbt_profiles
```

Provision the dedicated read-only account for Text-to-SQL / MCP:

```powershell
psql -U postgres -d marketmind_ai -f database/setup_readonly_role.sql
```

### 3. Generate Merchant Analytics, Risk & Predictive Artifacts

```powershell
python scripts/run_merchant_intelligence.py
```

### 4. Launch Dashboard & MCP Server

```powershell
# Launch Streamlit dashboard
streamlit run dashboard/app.py

# Or run the standalone MCP stdio server
python -m src.mcp_server.server
```

### 5. Run Automated Tests

```powershell
pytest tests/ -v
```

---

## Known Limitations

- **No Confirmed Fraud / AML Labels**: Olist is a public e-commerce dataset; risk scores and anomalies measure operational fulfillment, cancellation, review, and concentration patterns—never confirmed fraud or financial crime.
- **No Cost / Margin Columns**: Olist provides item price, freight, and payment values without COGS; net profit cannot be computed.
- **Small Monthly Forecasting History**: Only 24 historical months (Sep 2016 – Aug 2018) exist, so forecast rankings and residual diagnostics are exploratory and parametric confidence intervals are intentionally omitted.
- **Local Services**: Live PostgreSQL queries require PostgreSQL running and configured in `.env`; live generative LLM inference requires local Ollama or a configured `GROQ_API_KEY` (otherwise the assistant automatically uses its deterministic offline grounded fallback).
