"""Enterprise security, RBAC, PII masking, audit logging, and prompt guard."""

from src.security.audit import SecurityAuditLogger
from src.security.auth import AuthManager, AuthSession
from src.security.pii import (
    mask_dataframe_pii,
    mask_identifier,
    redact_secrets,
    sanitize_error_message,
)
from src.security.prompt_guard import (
    InjectionScanResult,
    sanitize_untrusted_context,
    scan_for_prompt_injection,
)
from src.security.rbac import (
    AuthorizationError,
    Permission,
    Role,
    has_permission,
    normalize_role,
    require_permission,
)

__all__ = [
    "AuthManager",
    "AuthSession",
    "AuthorizationError",
    "InjectionScanResult",
    "Permission",
    "Role",
    "SecurityAuditLogger",
    "has_permission",
    "mask_dataframe_pii",
    "mask_identifier",
    "normalize_role",
    "redact_secrets",
    "require_permission",
    "sanitize_error_message",
    "sanitize_untrusted_context",
    "scan_for_prompt_injection",
]
