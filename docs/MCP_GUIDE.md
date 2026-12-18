# MarketMind AI — Model Context Protocol (MCP) Guide

## Server Implementation (`src/mcp_server/server.py`)

MarketMind AI uses the official Python `mcp` SDK (`mcp 2.3.0`, `MCPServer`) over `stdio` transport, exposing 10 typed, read-only, RBAC-enforced analytical tools:

1. `get_merchant_summary` — Top merchants by revenue, orders, review score, or operational rates (`VIEW_MERCHANT_ANALYTICS`).
2. `get_merchant_risk_score` — Explainable 0–100 operational risk scores & factor contributions (`VIEW_RISK_SCORING`).
3. `get_merchant_anomalies` — Prior-window Z-score + IQR anomalies & investigation statuses (`VIEW_ANOMALIES`).
4. `compare_merchants` — Side-by-side comparison of 1–5 merchants (`VIEW_MERCHANT_ANALYTICS`).
5. `get_monthly_merchant_performance` — Monthly merchant or platform-wide trend rows (`VIEW_MERCHANT_ANALYTICS`).
6. `get_operational_kpis` — Platform-wide merchant, delivery, review, risk, and anomaly KPIs (`VIEW_DASHBOARDS`).
7. `get_customer_insights` — Privacy-safe aggregated RFM and customer-merchant state summaries (`VIEW_DASHBOARDS`).
8. `get_forecast_summary` — Automated CV-selected or manually overridden future revenue forecasts (`VIEW_DASHBOARDS`).
9. `search_business_knowledge` — Role-filtered FAISS RAG search (`USE_RAG`).
10. `execute_approved_analytics_query` — `sqlglot` AST-validated single-`SELECT` execution against approved `dbt_dev` tables (`RUN_TEXT_TO_SQL`).

## Running & Connecting an MCP Client

Start the server directly over stdio:

```powershell
.\.venv\Scripts\python.exe -m src.mcp_server.server
```

Connect programmatically using `src/mcp_server/client.py`:

```python
from src.mcp_server import list_mcp_tools, call_mcp_tool

tools = list_mcp_tools()
kpis = call_mcp_tool("get_operational_kpis", {"role": "Viewer", "actor": "analyst_1"})
```

For external MCP hosts (e.g. Claude Desktop / IDE MCP config):

```json
{
  "mcpServers": {
    "marketmind-ai": {
      "command": "C:/Users/Monika/OneDrive/Desktop/MarketMind-AI/.venv/Scripts/python.exe",
      "args": ["-m", "src.mcp_server.server"],
      "cwd": "C:/Users/Monika/OneDrive/Desktop/MarketMind-AI"
    }
  }
}
```
