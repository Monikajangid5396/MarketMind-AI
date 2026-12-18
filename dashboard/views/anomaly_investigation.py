"""Anomaly Investigation Workflow dashboard page."""

from __future__ import annotations

from typing import Callable

import plotly.express as px
import streamlit as st

from dashboard.components.layout import load_merchant_platform_data, render_page_header
from src.merchant_analytics import AnomalyWorkflowStore, VALID_INVESTIGATION_STATUSES
from src.security.audit import SecurityAuditLogger
from src.security.rbac import Permission, has_permission, require_permission


def render_anomaly_investigation_page(
    style_chart: Callable,
    username: str,
    user_role: str,
) -> None:
    render_page_header(
        "ANOMALY MONITORING",
        "Merchant Anomaly Detection & Investigation Workflow",
        "Prior-window Z-score + IQR operational anomaly alerts with persistent investigation statuses and audit trail.",
    )

    _, _, _, _, _, base_anomalies, _ = load_merchant_platform_data()
    workflow_store = AnomalyWorkflowStore()
    anomalies = workflow_store.apply_statuses(base_anomalies)

    if anomalies.empty:
        st.info("No statistical operational anomalies detected.")
        return

    sev_counts = anomalies["severity"].value_counts()
    status_counts = anomalies["investigation_status"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TOTAL ANOMALIES", f"{len(anomalies):,}")
    c2.metric("CRITICAL / HIGH", f"{int(sev_counts.get('Critical', 0) + sev_counts.get('High', 0)):,}")
    c3.metric("NEW / UNREVIEWED", f"{int(status_counts.get('New', 0)):,}")
    c4.metric("RESOLVED / FALSE POS.", f"{int(status_counts.get('Resolved', 0) + status_counts.get('False Positive', 0)):,}")

    st.divider()

    f1, f2, f3 = st.columns(3)
    with f1:
        sev_filter = st.selectbox("Severity", ["All", "Critical", "High", "Medium"], key="anom_sev")
    with f2:
        types = ["All"] + sorted(anomalies["anomaly_type"].unique().tolist())
        type_filter = st.selectbox("Anomaly Type", types, key="anom_type")
    with f3:
        st_filter = st.selectbox("Status", ["All", *VALID_INVESTIGATION_STATUSES], key="anom_status")

    filtered = anomalies.copy()
    if sev_filter != "All":
        filtered = filtered[filtered["severity"] == sev_filter]
    if type_filter != "All":
        filtered = filtered[filtered["anomaly_type"] == type_filter]
    if st_filter != "All":
        filtered = filtered[filtered["investigation_status"] == st_filter]

    left, right = st.columns(2)
    with left:
        by_type = anomalies.groupby(["anomaly_type", "severity"], as_index=False)["anomaly_id"].count()
        fig = px.bar(
            by_type,
            x="anomaly_type",
            y="anomaly_id",
            color="severity",
            title="Anomalies by Type & Severity",
            labels={"anomaly_id": "Count", "anomaly_type": "Anomaly Type"},
            color_discrete_map={"Critical": "#EF4444", "High": "#F97316", "Medium": "#38D9F5"},
        )
        st.plotly_chart(style_chart(fig, 350), width="stretch", key="anom_type_bar")

    with right:
        by_stat = anomalies["investigation_status"].value_counts().reset_index()
        by_stat.columns = ["status", "count"]
        fig = px.pie(
            by_stat,
            names="status",
            values="count",
            hole=0.65,
            title="Investigation Status Breakdown",
        )
        st.plotly_chart(style_chart(fig, 350), width="stretch", key="anom_status_pie")

    st.divider()
    st.markdown('<div class="section-heading">Anomaly Alerts Queue</div>', unsafe_allow_html=True)
    st.dataframe(filtered.head(100), hide_index=True, width="stretch")

    if has_permission(user_role, Permission.EXPORT_REPORTS):
        st.download_button(
            "Download Anomaly Report CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="marketmind_merchant_anomalies.csv",
            mime="text/csv",
            key="anom_download_csv",
        )

    st.divider()
    st.markdown('<div class="section-heading">Investigation Status Workflow</div>', unsafe_allow_html=True)

    if has_permission(user_role, Permission.UPDATE_ANOMALY_STATUS):
        if not filtered.empty:
            with st.form("anomaly_update_form"):
                sel_id = st.selectbox(
                    "Select Anomaly ID to Triage",
                    options=filtered["anomaly_id"].head(100).tolist(),
                    key="anom_triage_id",
                )
                new_stat = st.selectbox(
                    "New Investigation Status",
                    options=list(VALID_INVESTIGATION_STATUSES),
                    key="anom_triage_status",
                )
                notes = st.text_input(
                    "Analyst Investigation Notes",
                    placeholder="Document root cause or justification...",
                    key="anom_triage_notes",
                )
                submitted = st.form_submit_button("Update Status & Log Audit Trail")
                if submitted:
                    require_permission(user_role, Permission.UPDATE_ANOMALY_STATUS)
                    workflow_store.update_status(
                        anomaly_id=sel_id,
                        new_status=new_stat,
                        actor=username,
                        notes=notes,
                    )
                    SecurityAuditLogger().log_event(
                        "ANOMALY_STATUS_UPDATED",
                        actor=username,
                        role=user_role,
                        resource=sel_id,
                        outcome="SUCCESS",
                        details={"new_status": new_stat},
                    )
                    st.success(f"Updated `{sel_id}` to **{new_stat}**.")
                    st.rerun()
    else:
        st.info("Viewer role is read-only. Analyst or Admin permissions are required to update anomaly statuses.")

    audit_df = workflow_store.get_audit_log(limit=30)
    if not audit_df.empty:
        st.markdown('<div class="section-heading">Recent Anomaly Investigation Audit Trail</div>', unsafe_allow_html=True)
        st.dataframe(audit_df, hide_index=True, width="stretch")
