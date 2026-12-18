# MarketMind AI — Testing & Quality Assurance Guide

## Automated Test Suites (`tests/`)

| Test File | Scope |
|---|---|
| `tests/test_forecasting.py` | Sales data validation, 5 forecasting models across 3/6/12-month horizons, dynamic MAE/RMSE model selection, manual override, CSV export, real Olist CV check, and Streamlit `AppTest` UI smoke test. |
| `tests/test_merchant_analytics.py` | Merchant feature engineering, zero join-duplication financial reconciliation, explainable risk scoring, small-merchant safeguards (`<3` and `<10` orders), anomaly detection, SQLite workflow audit trail, recommendations, and governance assertions (using synthetic test fixtures). |
| `tests/test_security_and_genai.py` | Argon2id password hashing, 5-attempt lockout, session expiry, backend RBAC, PII masking, secret redaction, SQLGlot injection/write blocking, prompt-injection detection, FAISS RAG role filtering, offline grounded assistant fallback, and live MCP stdio server/client integration. |

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Notes on Environment Dependencies

- Tests use synthetic fixtures and local processed datasets so original Olist raw CSVs are never modified.
- Live PostgreSQL connection tests are excluded from default offline pytest runs when PostgreSQL is unreachable inside isolated sandboxes; verify PostgreSQL + dbt separately with `python scripts/test_db_connection.py` and `dbt test`.
