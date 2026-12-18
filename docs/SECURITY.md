# MarketMind AI — Security Architecture & Residual Risks

## Implemented Controls (`src/security/`, `src/text_to_sql/`)

1. **Authentication & Session Management (`auth.py`)**:
   - Passwords hashed with **Argon2id** (`argon2-cffi`, `Type.ID`).
   - Account lockout after **5** consecutive failed attempts (`15`-minute cooldown).
   - Session tokens generated via `secrets.token_urlsafe(32)` with configurable `SESSION_TTL_MINUTES` (default 60 min).
   - No hardcoded admin passwords in source code; first-run interactive Admin setup or `.env` bootstrap.
2. **Backend RBAC (`rbac.py`)**:
   - Roles: `Admin`, `Analyst`, `Viewer`.
   - Enforced on backend APIs, anomaly workflow mutations, Text-to-SQL, MCP tools, and user/audit admin actions (`require_permission`).
3. **Database Least Privilege & SQLGlot Guard (`database/setup_readonly_role.sql`, `src/text_to_sql/engine.py`)**:
   - Dedicated `marketmind_readonly` PostgreSQL role with `SELECT`-only access on approved `dbt_dev` marts, `default_transaction_read_only = on`, and `statement_timeout = '5000'`.
   - `sqlglot` AST validator blocks non-`SELECT` statements (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `TRUNCATE`, `Command`), multi-statement queries, disallowed schemas (`raw`, `pg_catalog`), dangerous functions (`pg_read_file`, `pg_sleep`), >4 joins, and injects/caps `LIMIT <= 100`.
4. **PII Masking & Secret Hygiene (`pii.py`)**:
   - `customer_unique_id` masked (`8d50f5...8455`) across dashboard tables and Text-to-SQL outputs.
   - `redact_secrets()` strips API keys, Bearer tokens, and DB passwords from audit logs and LLM outputs.
   - `sanitize_error_message()` prevents stack traces and psycopg2 DSN strings from reaching the UI.
5. **AI & RAG Guardrails (`prompt_guard.py`)**:
   - Detects instruction overrides, system prompt exfiltration, role hijacks, and SQL injection patterns.
   - Wraps retrieved RAG chunks as `[UNTRUSTED_KNOWLEDGE_CHUNK_*]`.

## Residual Risks & Operational Caveats

- Streamlit runs as a single-server web app; deploy behind HTTPS/TLS reverse proxy (e.g., Nginx/Caddy) in production so session cookies and credentials are encrypted in transit.
- `marketmind_readonly` role must be provisioned manually on PostgreSQL using `database/setup_readonly_role.sql` and configured in `.env`.
- Local SQLite databases (`data/security/*.db`, `data/processed/anomaly_workflow.db`) are excluded from Git via `.gitignore` and rely on host filesystem permissions.
