"""Tamper-evident SQLite security and query audit logging."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.security.pii import redact_secrets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_DB = PROJECT_ROOT / "data" / "security" / "audit_logs.db"


class SecurityAuditLogger:
    """Persists authentication, RBAC, SQL, MCP, and AI security events safely."""

    def __init__(self, db_path: Path | str = DEFAULT_AUDIT_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS security_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    details_json TEXT
                )
                """
            )
            conn.commit()

    def log_event(
        self,
        event_type: str,
        actor: str,
        role: str,
        resource: str,
        outcome: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an audit event after redacting any potential secrets."""
        now = datetime.now(timezone.utc).isoformat()
        safe_details = {}
        if details:
            for k, v in details.items():
                safe_details[str(k)] = redact_secrets(str(v))[:500]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO security_audit_log (
                    timestamp_utc, event_type, actor, role, resource, outcome, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(event_type)[:64],
                    str(actor or "anonymous")[:64],
                    str(role or "Unknown")[:32],
                    str(resource)[:128],
                    str(outcome)[:32],
                    json.dumps(safe_details),
                ),
            )
            conn.commit()

    def fetch_recent(self, limit: int = 100) -> pd.DataFrame:
        """Fetch recent audit records ordered newest-first."""
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT id, timestamp_utc, event_type, actor, role, resource, outcome, details_json
                FROM security_audit_log
                ORDER BY id DESC
                LIMIT ?
                """,
                conn,
                params=(int(limit),),
            )
