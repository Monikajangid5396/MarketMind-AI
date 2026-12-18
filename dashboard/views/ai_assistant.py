"""GenAI Business Intelligence Assistant & Secure Text-to-SQL page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.components.layout import render_page_header
from src.assistant import BusinessAssistantService
from src.llm import GroqProvider, OllamaProvider
from src.rag import KnowledgeBaseRAG
from src.security.rbac import Permission, has_permission
from src.text_to_sql import APPROVED_SCHEMA_CATALOG, SecureTextToSQLEngine, translate_question_to_sql


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "docs"


def render_ai_assistant_page(username: str, user_role: str) -> None:
    render_page_header(
        "GENAI + RAG + MCP + SECURE SQL",
        "AI Business Intelligence Assistant",
        "Grounded conversational BI powered by local-first LLM routing, FAISS RAG, MCP tools, and SQLGlot-validated queries.",
    )

    ollama_ok = OllamaProvider().is_available()
    groq_ok = GroqProvider().is_available()

    s1, s2, s3 = st.columns(3)
    s1.metric("OLLAMA (LOCAL)", "Online" if ollama_ok else "Offline")
    s2.metric("GROQ API", "Configured" if groq_ok else "Not Configured")
    s3.metric("OFFLINE GROUNDED FALLBACK", "Ready")

    chat_tab, sql_tab, rag_tab = st.tabs(
        ["Conversational BI Assistant", "Secure Text-to-SQL Explorer", "RAG Knowledge Base"]
    )

    service = BusinessAssistantService()

    with chat_tab:
        c_cfg1, c_cfg2 = st.columns([2, 1])
        with c_cfg1:
            provider_choice = st.selectbox(
                "LLM Provider",
                ["auto", "ollama", "groq", "offline"],
                index=0,
                key="ai_provider_choice",
                help="auto tries Ollama -> Groq -> Deterministic Offline Grounded Fallback.",
            )
        with c_cfg2:
            st.write("")
            if st.button("Clear My Chat History", key="ai_clear_history"):
                service.history.clear_history(username)
                st.session_state.pop("last_assistant_reply", None)
                st.rerun()

        st.caption(
            "Sample prompts: *Which merchants have the highest operational risk scores?*, "
            "*Summarize the latest anomaly report.*, *What is the expected future revenue?*, "
            "*Which product category generated the highest profit?*"
        )

        # Render persisted history
        history_turns = service.history.get_history(username, limit=12)
        for turn in history_turns:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])

        with st.form("ai_chat_form", clear_on_submit=True):
            question = st.text_input(
                "Ask a Business Intelligence Question",
                placeholder="e.g., Which merchants have the highest operational risk scores?",
                key="ai_chat_text_input",
            )
            ask_submitted = st.form_submit_button("Ask MarketMind AI")

        if ask_submitted and question.strip():
            with st.chat_message("user"):
                st.markdown(question)

            with st.spinner("Retrieving verified metrics, RAG sources, and generating answer..."):
                try:
                    reply = service.ask(
                        question=question,
                        actor=username,
                        role=user_role,
                        preferred_provider=provider_choice,
                        use_mcp_stdio=False,
                    )
                    st.session_state["last_assistant_reply"] = reply
                    with st.chat_message("assistant"):
                        st.markdown(reply.answer)
                        st.caption(
                            f"Provider: `{reply.provider}` ({reply.model}) | "
                            f"Tools: {', '.join(reply.tools_used)}"
                        )
                except Exception as exc:
                    st.error(f"Assistant error: {exc}")

        last_reply = st.session_state.get("last_assistant_reply")
        if last_reply is not None:
            if last_reply.security_warnings:
                for w in last_reply.security_warnings:
                    st.warning(w)
            with st.expander("Evidence, Citations & Executed SQL"):
                if last_reply.citations:
                    st.markdown("**Retrieved RAG Knowledge Citations**")
                    st.dataframe(pd.DataFrame(last_reply.citations), hide_index=True, width="stretch")
                if last_reply.sql_used:
                    st.markdown("**Validated Read-Only SQL**")
                    st.code(last_reply.sql_used, language="sql")
                if last_reply.data_rows:
                    st.dataframe(pd.DataFrame(last_reply.data_rows), hide_index=True, width="stretch")

    with sql_tab:
        if not has_permission(user_role, Permission.RUN_TEXT_TO_SQL):
            st.warning("Your current role (`Viewer`) cannot execute ad-hoc SQL queries. Ask an Analyst or Admin.")
        else:
            st.markdown(
                "Queries are parsed via **SQLGlot AST**, restricted to **single SELECT statements** "
                "on approved `dbt_dev` tables, capped at 100 rows, PII-masked, and executed via the "
                "configured read-only role (with local read-only analytical mirror fallback)."
            )
            nl_query = st.text_input(
                "Natural Language Query (optional auto-translate)",
                placeholder="e.g., Show top merchants by cancellation rate or highest risk scores",
                key="sql_nl_input",
            )
            default_sql = (
                translate_question_to_sql(nl_query)
                or "SELECT seller_id, seller_state, total_orders, total_product_revenue, operational_risk_score, risk_tier FROM dbt_dev.merchant_risk_scores WHERE operational_risk_score IS NOT NULL ORDER BY operational_risk_score DESC LIMIT 10"
            )
            sql_input = st.text_area("SQL Query (SELECT only)", value=default_sql, height=110, key="sql_editor")
            if st.button("Validate & Run Read-Only SQL", key="sql_run_btn"):
                try:
                    res = SecureTextToSQLEngine().execute_validated_sql(
                        sql=sql_input,
                        actor=username,
                        role=user_role,
                        question=nl_query,
                    )
                    st.success(res.explanation)
                    st.code(res.sql, language="sql")
                    st.dataframe(res.dataframe, hide_index=True, width="stretch")
                except Exception as exc:
                    st.error(f"Blocked / Failed: {exc}")

            with st.expander("Approved Schema Allowlist"):
                schema_rows = [
                    {"table": f"dbt_dev.{t}", "columns": ", ".join(sorted(cols))}
                    for t, cols in APPROVED_SCHEMA_CATALOG.items()
                ]
                st.dataframe(pd.DataFrame(schema_rows), hide_index=True, width="stretch")

    with rag_tab:
        rag = KnowledgeBaseRAG()
        chunk_count = rag.build_index_from_documents(persist=False)
        st.caption(f"Indexed **{chunk_count}** sanitized chunks using `{rag.embedder.backend_name}` + FAISS.")

        rag_q = st.text_input(
            "Search Business & Technical Knowledge",
            placeholder="e.g., how is operational risk score calculated?",
            key="rag_search_q",
        )
        if rag_q:
            allowed_levels = ("public", "analyst", "admin") if user_role == "Admin" else (
                ("public", "analyst") if user_role == "Analyst" else ("public",)
            )
            _, citations, flagged = rag.build_grounded_context(
                rag_q, top_k=4, allowed_access_levels=allowed_levels
            )
            if flagged:
                st.warning(f"Neutralized {flagged} suspicious instruction(s) in retrieved text.")
            if citations:
                st.dataframe(pd.DataFrame(citations), hide_index=True, width="stretch")
            else:
                st.info("No matching knowledge chunks found.")

        if has_permission(user_role, Permission.UPLOAD_KNOWLEDGE_DOCS):
            uploaded = st.file_uploader(
                "Upload Policy / Methodology Document (.txt or .md, max 512 KB)",
                type=["txt", "md"],
                key="rag_upload_doc",
            )
            if uploaded is not None:
                if uploaded.size > 512 * 1024:
                    st.error("File exceeds 512 KB size limit.")
                else:
                    safe_name = Path(uploaded.name).name.replace(" ", "_")
                    DOCS_DIR.mkdir(parents=True, exist_ok=True)
                    dest = DOCS_DIR / f"uploaded_{safe_name}"
                    dest.write_bytes(uploaded.getvalue())
                    st.success(f"Saved `{dest.name}` to knowledge docs and ready for RAG indexing.")
