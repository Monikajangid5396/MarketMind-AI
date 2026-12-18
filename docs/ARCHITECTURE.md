# MarketMind AI — System Architecture

## Architectural Layers

1. **Ingestion & Warehouse Layer**
   - `src/etl/load_olist_data.py` loads 9 Olist CSV files into PostgreSQL schema `raw`.
   - `marketmind_dbt/` transforms `raw` tables into `dbt_dev` staging (`stg_*`), intermediate (`int_*`), and mart (`fct_*`, `dim_*`) relations.
   - `int_merchant_order_facts` pre-aggregates `stg_payments` and `stg_reviews` at `order_id` grain and `int_order_items_enriched` at `(seller_id, order_id)` grain to prevent fan-out join duplication.

2. **Analytical & ML Services (`src/`)**
   - `src/forecasting/`: Unified 5-model monthly revenue forecasting engine connected to 12-fold expanding-window cross-validation (`MAE`/`RMSE` selection + manual override).
   - `src/merchant_analytics/`: Merchant scorecards (`features.py`), explainable operational risk scoring (`risk_scoring.py`), prior-window Z-score + IQR anomaly detection + SQLite workflow (`anomaly_detection.py`), and leak-free chronological ML evaluation (`predictive.py`).
   - `src/recommendations/`: Evidence-backed business action generator (`engine.py`).
   - `src/governance/`: Reconciliation, bounds checks, and artifact freshness checks (`checks.py`).

3. **Security & Access Control (`src/security/`)**
   - Argon2id authentication (`auth.py`) with 5-attempt brute-force lockout and expiring tokens.
   - Backend RBAC (`rbac.py`) across `Admin`, `Analyst`, and `Viewer`.
   - PII masking (`pii.py`), secret redaction, prompt-injection defense (`prompt_guard.py`), and SQLite security audit logging (`audit.py`).

4. **GenAI, RAG, Text-to-SQL & MCP (`src/llm/`, `src/rag/`, `src/text_to_sql/`, `src/mcp_server/`, `src/assistant/`)**
   - `resolve_llm_provider` routes `Ollama` -> `Groq` -> `OfflineGroundedProvider`.
   - `KnowledgeBaseRAG` indexes markdown docs and dbt YAML/SQL into FAISS with access-level filtering and untrusted-context wrapping.
   - `SecureTextToSQLEngine` parses queries with `sqlglot`, enforces `SELECT`-only AST rules, allowlists tables/columns, caps rows, masks PII, and executes via `READONLY_DB_USER` (or read-only SQLite mirror fallback).
   - `src/mcp_server/server.py` exposes 10 typed BI tools over official `mcp` 2.x `MCPServer` (`stdio` transport).

5. **Presentation Layer (`dashboard/`)**
   - Modular Streamlit app (`dashboard/app.py`) delegating pages to `dashboard/pages/*.py` and shared data loaders to `dashboard/components/layout.py`.

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit Dashboard
    participant Auth as Argon2id + RBAC
    participant Asst as BusinessAssistantService
    participant MCP as MCPServer (stdio)
    participant SQL as SQLGlot + ReadOnly DB
    participant RAG as FAISS RAG
    participant LLM as Ollama / Groq / Offline

    User->>UI: Ask BI / Risk Question
    UI->>Auth: Validate session & USE_AI_ASSISTANT
    UI->>Asst: ask(question, actor, role)
    Asst->>Asst: scan_for_prompt_injection(question)
    Asst->>MCP: Call typed BI/Risk/Anomaly tools
    Asst->>RAG: Search sanitized docs (role-filtered)
    opt SQL intent & Analyst/Admin role
        Asst->>SQL: validate_sql_query (SQLGlot AST) + execute READ ONLY
    end
    Asst->>LLM: Generate grounded answer from verified tool outputs
    LLM-->>Asst: Grounded response
    Asst-->>UI: Answer + Citations + SQL + Audit Event
```
