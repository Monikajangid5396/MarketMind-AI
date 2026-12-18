"""Role-Based Access Control (RBAC) policy and backend enforcement."""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet


class Role(str, Enum):
    ADMIN = "Admin"
    ANALYST = "Analyst"
    VIEWER = "Viewer"


class Permission(str, Enum):
    VIEW_DASHBOARDS = "view_dashboards"
    VIEW_MERCHANT_ANALYTICS = "view_merchant_analytics"
    VIEW_RISK_SCORING = "view_risk_scoring"
    VIEW_ANOMALIES = "view_anomalies"
    UPDATE_ANOMALY_STATUS = "update_anomaly_status"
    VIEW_RECOMMENDATIONS = "view_recommendations"
    USE_AI_ASSISTANT = "use_ai_assistant"
    USE_RAG = "use_rag"
    RUN_TEXT_TO_SQL = "run_text_to_sql"
    USE_MCP_TOOLS = "use_mcp_tools"
    EXPORT_REPORTS = "export_reports"
    VIEW_GOVERNANCE = "view_governance"
    VIEW_AUDIT_LOGS = "view_audit_logs"
    MANAGE_USERS = "manage_users"
    UPLOAD_KNOWLEDGE_DOCS = "upload_knowledge_docs"


ROLE_PERMISSIONS: Dict[Role, FrozenSet[Permission]] = {
    Role.VIEWER: frozenset(
        {
            Permission.VIEW_DASHBOARDS,
            Permission.VIEW_MERCHANT_ANALYTICS,
            Permission.VIEW_RISK_SCORING,
            Permission.VIEW_ANOMALIES,
            Permission.VIEW_RECOMMENDATIONS,
            Permission.USE_AI_ASSISTANT,
            Permission.USE_RAG,
            Permission.VIEW_GOVERNANCE,
        }
    ),
    Role.ANALYST: frozenset(
        {
            Permission.VIEW_DASHBOARDS,
            Permission.VIEW_MERCHANT_ANALYTICS,
            Permission.VIEW_RISK_SCORING,
            Permission.VIEW_ANOMALIES,
            Permission.UPDATE_ANOMALY_STATUS,
            Permission.VIEW_RECOMMENDATIONS,
            Permission.USE_AI_ASSISTANT,
            Permission.USE_RAG,
            Permission.RUN_TEXT_TO_SQL,
            Permission.USE_MCP_TOOLS,
            Permission.EXPORT_REPORTS,
            Permission.VIEW_GOVERNANCE,
            Permission.UPLOAD_KNOWLEDGE_DOCS,
        }
    ),
    Role.ADMIN: frozenset(Permission),
}


class AuthorizationError(PermissionError):
    """Raised when a backend operation is denied by RBAC."""


def normalize_role(role: str | Role) -> Role:
    if isinstance(role, Role):
        return role
    for item in Role:
        if item.value.lower() == str(role).strip().lower():
            return item
    raise AuthorizationError(f"Unknown role: {role}")


def has_permission(role: str | Role, permission: Permission | str) -> bool:
    """Return True if `role` grants `permission`."""
    try:
        norm_role = normalize_role(role)
        perm = permission if isinstance(permission, Permission) else Permission(permission)
    except (ValueError, AuthorizationError):
        return False
    return perm in ROLE_PERMISSIONS.get(norm_role, frozenset())


def require_permission(role: str | Role, permission: Permission | str) -> None:
    """Enforce backend authorization, raising AuthorizationError if denied."""
    if not has_permission(role, permission):
        perm_name = permission.value if isinstance(permission, Permission) else str(permission)
        raise AuthorizationError(
            f"Access denied: role '{role}' lacks '{perm_name}' permission."
        )
