"""Data Governance, Quality Monitoring, Audit Logs & User RBAC Management page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header
from src.governance import check_artifact_freshness, run_data_quality_checks
from src.merchant_analytics.features import build_merchant_analytics
from src.security.audit import SecurityAuditLogger
from src.security.auth import AuthManager
from src.security.rbac import Permission, Role, has_permission


def render_data_governance_page(username: str, user_role: str) -> None:
    render_page_header(
        "DATA GOVERNANCE & SECURITY",
        "Data Quality, Freshness, Audit Logs & Access Control",
        "Pipeline reconciliation assertions, artifact freshness, PII masking policy, and RBAC administration.",
    )

    scorecard, _, _, _, _, _, _ = load_merchant_platform_data()
    freshness_df = check_artifact_freshness()

    # Load reconciliation summary if present
    from pathlib import Path
    import json

    summary_path = Path(__file__).resolve().parents[2] / "reports" / "analysis" / "merchant_pipeline_summary.json"
    if summary_path.exists():
        reconciliation = json.loads(summary_path.read_text(encoding="utf-8")).get("reconciliation", {})
    else:
        bundle = build_merchant_analytics(save_outputs=False)
        reconciliation = bundle.reconciliation

    dq_df = run_data_quality_checks(scorecard, reconciliation)

    passed = int((dq_df["status"] == "PASS").sum())
    avail_artifacts = int((freshness_df["status"] == "Available").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("QUALITY CHECKS PASSED", f"{passed} / {len(dq_df)}")
    c2.metric("AVAILABLE ARTIFACTS", f"{avail_artifacts} / {len(freshness_df)}")
    c3.metric("PII MASKING", "Enforced")
    c4.metric("ACTIVE ROLE", user_role)

    st.divider()

    st.markdown('<div class="section-heading">Automated Data Quality Assertions</div>', unsafe_allow_html=True)
    st.dataframe(dq_df, hide_index=True, width="stretch")

    st.markdown('<div class="section-heading">Dataset & Analytics Artifact Freshness</div>', unsafe_allow_html=True)
    st.dataframe(freshness_df, hide_index=True, width="stretch")

    st.divider()

    if has_permission(user_role, Permission.VIEW_AUDIT_LOGS):
        st.markdown('<div class="section-heading">Security & Query Audit Log (Admin Only)</div>', unsafe_allow_html=True)
        audit_df = SecurityAuditLogger().fetch_recent(limit=50)
        if audit_df.empty:
            st.info("No audit log events recorded yet.")
        else:
            st.dataframe(audit_df, hide_index=True, width="stretch")
    else:
        st.info("Security audit log details require the `Admin` role.")

    if has_permission(user_role, Permission.MANAGE_USERS):
        st.divider()
        st.markdown('<div class="section-heading">User & RBAC Administration (Argon2id)</div>', unsafe_allow_html=True)
        auth = AuthManager()
        users_df = pd.DataFrame(auth.list_users())
        if not users_df.empty:
            st.dataframe(users_df, hide_index=True, width="stretch")

        with st.form("admin_create_user_form"):
            new_u = st.text_input("New Username (3-40 chars)", key="adm_new_u")
            new_p = st.text_input("Initial Password (min 8 chars)", type="password", key="adm_new_p")
            new_r = st.selectbox("Assign Role", [r.value for r in Role], index=1, key="adm_new_r")
            if st.form_submit_button("Create User Account"):
                try:
                    auth.create_user(new_u, new_p, new_r)
                    st.success(f"Created user `{new_u}` with role `{new_r}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not create user: {exc}")
