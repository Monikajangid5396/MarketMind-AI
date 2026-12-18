"""PII masking, secret redaction, and safe error sanitization."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


SECRET_PATTERNS = (
    re.compile(r"(gsk_[A-Za-z0-9]{12,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-\._~\+/]+=*)", re.IGNORECASE),
    re.compile(r"(postgresql(?:\+\w+)?://[^:\s]+:)([^@\s]+)(@)", re.IGNORECASE),
    re.compile(r"(password\s*[=:]\s*['\"]?)([^\s'\";]+)", re.IGNORECASE),
)

DEFAULT_PII_COLUMNS = (
    "customer_unique_id",
    "customer_id",
    "email",
    "phone",
    "customer_zip_code_prefix",
)


def mask_identifier(value: object, visible_prefix: int = 6, visible_suffix: int = 4) -> str:
    """Deterministically mask an identifier so raw PII is not displayed."""
    if value is None or pd.isna(value):
        return "N/A"
    text = str(value).strip()
    if not text:
        return "N/A"
    if len(text) <= visible_prefix + visible_suffix:
        return text[:2] + "***"
    return f"{text[:visible_prefix]}...{text[-visible_suffix:]}"


def mask_dataframe_pii(
    df: pd.DataFrame,
    columns: Iterable[str] = DEFAULT_PII_COLUMNS,
) -> pd.DataFrame:
    """Return a copy of `df` with specified PII columns masked."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].apply(mask_identifier)
    return out


def redact_secrets(text: str) -> str:
    """Redact potential API keys, tokens, and DB passwords from strings/logs."""
    if not text:
        return ""
    masked = str(text)
    for idx, pattern in enumerate(SECRET_PATTERNS):
        if idx in (3, 4):
            masked = pattern.sub(r"\1***REDACTED***" + (r"\3" if idx == 3 else ""), masked)
        else:
            masked = pattern.sub("***REDACTED***", masked)
    return masked


def sanitize_error_message(exc: Exception, context: str = "Operation") -> str:
    """Produce a safe user-facing error message without leaking internals."""
    raw = str(exc)
    redacted = redact_secrets(raw)
    # Strip filesystem paths and SQLAlchemy connection strings
    redacted = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", redacted)
    redacted = re.sub(r"/[^\s'\"]+\.py", "[module]", redacted)
    if "OperationalError" in type(exc).__name__ or "psycopg2" in raw.lower():
        return f"{context} failed due to a database connectivity or permission issue."
    if len(redacted) > 220:
        redacted = redacted[:217] + "..."
    return f"{context} error: {redacted}"
