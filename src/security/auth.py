"""Argon2id authentication, brute-force lockout, and session management."""

from __future__ import annotations

import os
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from argon2 import PasswordHasher, Type
from argon2.exceptions import VerifyMismatchError

from src.security.audit import SecurityAuditLogger
from src.security.rbac import Role, normalize_role


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUTH_DB = PROJECT_ROOT / "data" / "security" / "auth.db"

MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 15
DEFAULT_SESSION_TTL_MINUTES = 60


@dataclass(frozen=True)
class AuthSession:
    token: str
    username: str
    role: Role
    expires_at: datetime


class AuthManager:
    """Manages users, Argon2id password hashes, lockouts, and expiring sessions."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_AUTH_DB,
        audit_logger: Optional[SecurityAuditLogger] = None,
        session_ttl_minutes: int = DEFAULT_SESSION_TTL_MINUTES,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit = audit_logger or SecurityAuditLogger()
        self.session_ttl_minutes = session_ttl_minutes
        self._hasher = PasswordHasher(
            time_cost=2,
            memory_cost=65536,
            parallelism=2,
            hash_len=32,
            type=Type.ID,
        )
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def has_any_users(self) -> bool:
        with self._connect() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM users")
            return int(cur.fetchone()[0]) > 0

    def bootstrap_from_env(self) -> bool:
        """Optionally create initial admin user from MARKETMIND_ADMIN_PASSWORD env var."""
        if self.has_any_users():
            return False
        admin_user = os.getenv("MARKETMIND_ADMIN_USER", "admin").strip()
        admin_pw = os.getenv("MARKETMIND_ADMIN_PASSWORD", "").strip()
        if not admin_pw or len(admin_pw) < 10:
            return False
        self.create_user(admin_user, admin_pw, Role.ADMIN)
        return True

    def create_user(
        self,
        username: str,
        password: str,
        role: str | Role = Role.VIEWER,
    ) -> None:
        clean_user = str(username).strip().lower()
        if not clean_user or len(clean_user) < 3 or len(clean_user) > 40:
            raise ValueError("Username must be between 3 and 40 characters.")
        if not password or len(password) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        norm_role = normalize_role(role)
        pw_hash = self._hasher.hash(password)
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT username FROM users WHERE username = ?", (clean_user,)
            )
            if cur.fetchone():
                raise ValueError(f"User '{clean_user}' already exists.")
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (clean_user, pw_hash, norm_role.value, now),
            )
            conn.commit()

        self.audit.log_event(
            event_type="USER_CREATED",
            actor="system",
            role=norm_role.value,
            resource=f"user:{clean_user}",
            outcome="SUCCESS",
        )

    def authenticate(self, username: str, password: str) -> AuthSession:
        """Verify credentials, enforce lockout, and return a new AuthSession."""
        clean_user = str(username or "").strip().lower()
        now = datetime.now(timezone.utc)

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT password_hash, role, is_active, failed_attempts, locked_until
                FROM users WHERE username = ?
                """,
                (clean_user,),
            )
            row = cur.fetchone()
            if not row:
                self.audit.log_event(
                    "LOGIN_ATTEMPT", clean_user or "unknown", "Unknown", "auth", "FAILURE",
                    {"reason": "unknown_user"},
                )
                raise ValueError("Invalid username or password.")

            pw_hash, role_str, is_active, failed_attempts, locked_until = row
            if not is_active:
                self.audit.log_event(
                    "LOGIN_ATTEMPT", clean_user, role_str, "auth", "DENIED",
                    {"reason": "inactive_account"},
                )
                raise ValueError("Account is disabled.")

            if locked_until:
                lock_dt = datetime.fromisoformat(locked_until)
                if now < lock_dt:
                    remaining_min = max(1, int((lock_dt - now).total_seconds() // 60) + 1)
                    self.audit.log_event(
                        "LOGIN_LOCKED", clean_user, role_str, "auth", "DENIED",
                        {"remaining_minutes": remaining_min},
                    )
                    raise ValueError(
                        f"Account temporarily locked due to repeated failed attempts. "
                        f"Try again in ~{remaining_min} minute(s)."
                    )

            try:
                self._hasher.verify(pw_hash, password)
            except VerifyMismatchError:
                new_attempts = int(failed_attempts) + 1
                new_lock = (
                    (now + timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
                    if new_attempts >= MAX_FAILED_ATTEMPTS
                    else None
                )
                conn.execute(
                    """
                    UPDATE users
                    SET failed_attempts = ?, locked_until = ?
                    WHERE username = ?
                    """,
                    (new_attempts, new_lock, clean_user),
                )
                conn.commit()
                self.audit.log_event(
                    "LOGIN_ATTEMPT", clean_user, role_str, "auth", "FAILURE",
                    {"failed_attempts": new_attempts, "locked": bool(new_lock)},
                )
                if new_lock:
                    raise ValueError(
                        f"Maximum failed login attempts reached. Account locked for {LOCKOUT_MINUTES} minutes."
                    )
                raise ValueError("Invalid username or password.")

            # Reset failed attempts and rehash if needed
            conn.execute(
                "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE username = ?",
                (clean_user,),
            )
            token = secrets.token_urlsafe(32)
            expires_at = now + timedelta(minutes=self.session_ttl_minutes)
            conn.execute(
                """
                INSERT INTO sessions (token, username, role, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (token, clean_user, role_str, now.isoformat(), expires_at.isoformat()),
            )
            conn.commit()

        norm_role = normalize_role(role_str)
        self.audit.log_event(
            "LOGIN_SUCCESS", clean_user, norm_role.value, "auth", "SUCCESS"
        )
        return AuthSession(
            token=token,
            username=clean_user,
            role=norm_role,
            expires_at=expires_at,
        )

    def validate_session(self, token: str) -> Optional[AuthSession]:
        """Validate session token and reject expired sessions."""
        if not token:
            return None
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT username, role, expires_at FROM sessions WHERE token = ?",
                (token,),
            )
            row = cur.fetchone()
            if not row:
                return None
            username, role_str, expires_str = row
            expires_at = datetime.fromisoformat(expires_str)
            if now >= expires_at:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
                conn.commit()
                self.audit.log_event(
                    "SESSION_EXPIRED", username, role_str, "auth", "EXPIRED"
                )
                return None
            return AuthSession(
                token=token,
                username=username,
                role=normalize_role(role_str),
                expires_at=expires_at,
            )

    def logout(self, token: str) -> None:
        if not token:
            return
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT username, role FROM sessions WHERE token = ?", (token,)
            )
            row = cur.fetchone()
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
        if row:
            self.audit.log_event("LOGOUT", row[0], row[1], "auth", "SUCCESS")

    def list_users(self) -> list[dict[str, object]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT username, role, is_active, failed_attempts, locked_until, created_at FROM users ORDER BY created_at"
            )
            cols = ["username", "role", "is_active", "failed_attempts", "locked_until", "created_at"]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
