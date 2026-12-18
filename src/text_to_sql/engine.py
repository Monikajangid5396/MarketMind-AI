"""Secure Text-to-SQL validation and read-only execution engine using SQLGlot."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from src.security.audit import SecurityAuditLogger
from src.security.pii import mask_dataframe_pii, sanitize_error_message
from src.security.rbac import Permission, require_permission


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports" / "analysis"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAX_ALLOWED_ROWS = 100
STATEMENT_TIMEOUT_MS = 5000

APPROVED_SCHEMA_CATALOG: Dict[str, Set[str]] = {
    "fct_sales": {
        "order_id",
        "customer_id",
        "customer_unique_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "total_items",
        "total_product_value",
        "total_freight_value",
        "total_payment",
        "delivery_delay_days",
    },
    "dim_customers": {
        "customer_unique_id",
        "customer_city",
        "customer_state",
        "total_orders",
        "total_spent",
        "average_order_value",
        "delivered_orders",
        "cancelled_orders",
        "delivery_success_rate",
    },
    "dim_products": {
        "product_id",
        "product_category_name",
        "product_weight_g",
        "total_units_sold",
        "total_sales_value",
        "average_selling_price",
        "total_freight_value",
    },
    "fct_customer_behavior": {
        "customer_unique_id",
        "total_orders",
        "total_spent",
        "average_order_value",
        "first_purchase_date",
        "last_purchase_date",
        "customer_type",
        "avg_days_between_orders",
    },
    "fct_delivery_performance": {
        "order_id",
        "customer_unique_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "actual_delivery_days",
        "delivery_delay_days",
        "delivery_status",
    },
    "fct_merchant_performance": {
        "seller_id",
        "seller_city",
        "seller_state",
        "total_orders",
        "delivered_orders",
        "cancelled_orders",
        "total_items_sold",
        "total_product_revenue",
        "total_freight_value",
        "total_gross_value",
        "total_allocated_payment",
        "avg_order_value",
        "cancellation_rate_pct",
        "delivery_delay_rate_pct",
        "avg_delivery_days",
        "avg_late_delay_days",
        "reviewed_orders",
        "avg_review_score",
        "low_review_rate_pct",
        "unique_customers",
        "active_months",
    },
    "fct_merchant_monthly": {
        "seller_id",
        "order_month",
        "monthly_orders",
        "monthly_delivered_orders",
        "monthly_cancelled_orders",
        "monthly_late_orders",
        "monthly_items_sold",
        "monthly_product_revenue",
        "monthly_freight_value",
        "monthly_gross_value",
        "monthly_allocated_payment",
        "monthly_avg_review_score",
        "monthly_cancellation_rate_pct",
        "monthly_delay_rate_pct",
    },
    "merchant_risk_scores": {
        "seller_id",
        "seller_city",
        "seller_state",
        "total_orders",
        "total_product_revenue",
        "cancellation_rate_pct",
        "delivery_delay_rate_pct",
        "avg_review_score",
        "operational_risk_score",
        "risk_tier",
        "primary_risk_driver",
        "risk_explanation",
        "isolation_forest_outlier",
    },
    "merchant_anomalies": {
        "anomaly_id",
        "seller_id",
        "detection_period",
        "anomaly_type",
        "observed_value",
        "historical_baseline",
        "deviation",
        "z_score",
        "severity",
        "explanation",
        "recommended_action",
        "investigation_status",
    },
}

ALLOWED_SCHEMAS: Set[str] = {"", "dbt_dev"}

FORBIDDEN_FUNCTIONS: Set[str] = {
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_sleep",
    "dblink",
    "dblink_exec",
    "lo_import",
    "lo_export",
    "query_to_xml",
    "set_config",
}

FORBIDDEN_AST_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Merge,
    exp.Grant,
)


class SQLValidationError(ValueError):
    """Raised when generated or supplied SQL violates security rules."""


@dataclass(frozen=True)
class SQLValidationResult:
    valid: bool
    normalized_sql: str
    referenced_tables: Tuple[str, ...]
    applied_limit: int


@dataclass(frozen=True)
class TextToSQLResult:
    question: str
    sql: str
    dataframe: pd.DataFrame
    backend: str
    explanation: str
    row_count: int


def validate_sql_query(
    sql: str,
    max_rows: int = MAX_ALLOWED_ROWS,
    max_joins: int = 4,
) -> SQLValidationResult:
    """Parse and strictly validate SQL using SQLGlot AST inspection."""
    if not sql or not sql.strip():
        raise SQLValidationError("SQL query cannot be empty.")

    raw_sql = sql.strip()
    # Strip optional markdown code fences if an LLM included them
    raw_sql = re.sub(r"^```(?:sql)?\s*", "", raw_sql, flags=re.IGNORECASE)
    raw_sql = re.sub(r"\s*```$", "", raw_sql).strip()

    try:
        parsed = sqlglot.parse(raw_sql, read="postgres")
    except Exception as exc:
        raise SQLValidationError(f"Invalid SQL syntax: {exc}") from exc

    expressions = [e for e in parsed if e is not None]
    if len(expressions) != 1:
        raise SQLValidationError(
            "Only a single SQL statement is permitted (multiple statements blocked)."
        )

    stmt = expressions[0]
    if not isinstance(stmt, exp.Select):
        raise SQLValidationError(
            f"Only SELECT queries are permitted; '{type(stmt).__name__}' is blocked."
        )

    # Walk full AST for forbidden nodes, dangerous functions, and schema/table allowlists
    cte_names: Set[str] = set()
    for cte in stmt.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            cte_names.add(alias.lower())

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_AST_TYPES):
            raise SQLValidationError(
                f"Forbidden SQL operation detected: {type(node).__name__}."
            )
        if isinstance(node, exp.Anonymous):
            fn_name = str(node.name).lower()
            if fn_name in FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(f"Forbidden SQL function: {fn_name}")
        if isinstance(node, exp.Func):
            fn_name = node.sql_name().lower()
            if fn_name in FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(f"Forbidden SQL function: {fn_name}")

    joins = list(stmt.find_all(exp.Join))
    if len(joins) > max_joins:
        raise SQLValidationError(
            f"Query exceeds maximum complexity limit ({len(joins)} joins > {max_joins})."
        )

    referenced_tables: List[str] = []
    for table in stmt.find_all(exp.Table):
        schema_name = (table.db or "").lower()
        table_name = (table.name or "").lower()
        if table_name in cte_names and not schema_name:
            continue
        if schema_name not in ALLOWED_SCHEMAS:
            raise SQLValidationError(
                f"Access to schema '{schema_name}' is not permitted."
            )
        if table_name not in APPROVED_SCHEMA_CATALOG:
            raise SQLValidationError(
                f"Table '{table_name}' is not in the approved analytics allowlist."
            )
        referenced_tables.append(table_name)

    if not referenced_tables:
        raise SQLValidationError(
            "Query must reference at least one approved analytical table."
        )

    # Check explicit column names when unambiguous single table or qualified
    allowed_all_cols: Set[str] = set()
    for t in referenced_tables:
        allowed_all_cols |= APPROVED_SCHEMA_CATALOG[t]

    for col in stmt.find_all(exp.Column):
        col_name = (col.name or "").lower()
        if not col_name or col_name == "*":
            continue
        # Allow aliases declared in SELECT projections
        if col_name not in allowed_all_cols:
            # Check if column matches a table alias or SELECT alias before rejecting
            select_aliases = {
                a.alias.lower()
                for a in stmt.find_all(exp.Alias)
                if a.alias
            }
            if col_name not in select_aliases:
                raise SQLValidationError(
                    f"Column '{col_name}' is not permitted on the referenced approved tables."
                )

    # Enforce row limit <= max_rows via AST
    limit_node = stmt.args.get("limit")
    applied_limit = max_rows
    if limit_node and isinstance(limit_node.expression, exp.Literal):
        try:
            requested = int(limit_node.expression.this)
            applied_limit = max(1, min(requested, max_rows))
        except Exception:
            applied_limit = max_rows
    stmt.set("limit", exp.Limit(expression=exp.Literal.number(applied_limit)))

    normalized_sql = stmt.sql(dialect="postgres")
    return SQLValidationResult(
        valid=True,
        normalized_sql=normalized_sql,
        referenced_tables=tuple(sorted(set(referenced_tables))),
        applied_limit=applied_limit,
    )


def translate_question_to_sql(question: str) -> Optional[str]:
    """Deterministic NL-to-SQL mapper for core BI/merchant/risk questions."""
    q = (question or "").strip().lower()
    if not q:
        return None

    if "top" in q and ("product categor" in q or "category" in q):
        return (
            "SELECT product_category_name, COUNT(DISTINCT product_id) AS products, "
            "SUM(total_units_sold) AS units_sold, ROUND(SUM(total_sales_value), 2) AS revenue "
            "FROM dbt_dev.dim_products GROUP BY product_category_name ORDER BY revenue DESC LIMIT 10"
        )
    if "highest" in q and ("risk" in q or "merchant" in q or "seller" in q):
        return (
            "SELECT seller_id, seller_state, total_orders, total_product_revenue, "
            "cancellation_rate_pct, delivery_delay_rate_pct, avg_review_score, "
            "operational_risk_score, risk_tier, primary_risk_driver "
            "FROM dbt_dev.merchant_risk_scores "
            "WHERE operational_risk_score IS NOT NULL "
            "ORDER BY operational_risk_score DESC LIMIT 15"
        )
    if "anomal" in q:
        return (
            "SELECT anomaly_id, seller_id, detection_period, anomaly_type, "
            "observed_value, historical_baseline, z_score, severity, investigation_status "
            "FROM dbt_dev.merchant_anomalies ORDER BY ABS(z_score) DESC LIMIT 20"
        )
    if "state" in q and ("sale" in q or "revenue" in q or "merchant" in q):
        return (
            "SELECT seller_state, COUNT(*) AS merchants, SUM(total_orders) AS total_orders, "
            "ROUND(SUM(total_product_revenue), 2) AS product_revenue, "
            "ROUND(AVG(avg_review_score), 2) AS avg_review_score "
            "FROM dbt_dev.fct_merchant_performance GROUP BY seller_state ORDER BY product_revenue DESC LIMIT 15"
        )
    if "cancellation" in q:
        return (
            "SELECT seller_id, seller_state, total_orders, cancelled_orders, "
            "cancellation_rate_pct, total_product_revenue "
            "FROM dbt_dev.fct_merchant_performance "
            "WHERE total_orders >= 10 ORDER BY cancellation_rate_pct DESC LIMIT 15"
        )
    if "delivery" in q:
        return (
            "SELECT delivery_status, COUNT(DISTINCT order_id) AS total_orders, "
            "ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days, "
            "ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days "
            "FROM dbt_dev.fct_delivery_performance GROUP BY delivery_status ORDER BY total_orders DESC LIMIT 10"
        )
    if "total revenue" in q or "overall revenue" in q or "total orders" in q:
        return (
            "SELECT COUNT(DISTINCT order_id) AS total_orders, "
            "ROUND(SUM(total_product_value), 2) AS total_product_revenue, "
            "ROUND(SUM(total_payment), 2) AS total_payment_value "
            "FROM dbt_dev.fct_sales LIMIT 1"
        )
    return None


class SecureTextToSQLEngine:
    """Validates and executes read-only analytics SQL with RBAC & audit logging."""

    def __init__(
        self,
        audit_logger: Optional[SecurityAuditLogger] = None,
    ) -> None:
        self.audit = audit_logger or SecurityAuditLogger()

    def _get_readonly_pg_engine(self):
        user = os.getenv("READONLY_DB_USER", "").strip()
        pw = os.getenv("READONLY_DB_PASSWORD", "").strip()
        db_name = os.getenv("DB_NAME", "").strip()
        host = os.getenv("DB_HOST", "127.0.0.1").strip()
        port = int(os.getenv("DB_PORT", "5432"))

        if not (user and pw and db_name):
            return None

        url = URL.create(
            drivername="postgresql+psycopg2",
            username=user,
            password=pw,
            host=host,
            port=port,
            database=db_name,
        )
        return create_engine(
            url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 4},
        )

    def _execute_local_sqlite_mirror(self, normalized_sql: str) -> pd.DataFrame:
        """Read-only SQLite mirror over local analytics CSVs when PG is unreachable."""
        sqlite_sql = re.sub(r"\bdbt_dev\.", "", normalized_sql, flags=re.IGNORECASE)
        conn = sqlite3.connect(":memory:")
        try:
            mappings = {
                "fct_merchant_performance": REPORTS_DIR / "merchant_scorecard.csv",
                "fct_merchant_monthly": REPORTS_DIR / "merchant_monthly_trends.csv",
                "merchant_risk_scores": REPORTS_DIR / "merchant_risk_scores.csv",
                "merchant_anomalies": REPORTS_DIR / "merchant_anomalies.csv",
            }
            loaded_tables: Set[str] = set()
            for tbl, path in mappings.items():
                if path.exists():
                    pd.read_csv(path).to_sql(tbl, conn, index=False, if_exists="replace")
                    loaded_tables.add(tbl)

            # Check if queried tables are available in local mirror
            needed = set(
                re.findall(
                    r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)",
                    sqlite_sql,
                    flags=re.IGNORECASE,
                )
            )
            missing = needed - loaded_tables
            if missing:
                raise RuntimeError(
                    f"PostgreSQL database is unavailable and local mirror lacks table(s): {sorted(missing)}"
                )

            conn.execute("PRAGMA query_only = ON;")
            return pd.read_sql_query(sqlite_sql, conn)
        finally:
            conn.close()

    def execute_validated_sql(
        self,
        sql: str,
        actor: str,
        role: str,
        question: str = "",
        max_rows: int = MAX_ALLOWED_ROWS,
    ) -> TextToSQLResult:
        """Enforce RBAC, validate AST via SQLGlot, execute read-only, mask PII, and audit."""
        require_permission(role, Permission.RUN_TEXT_TO_SQL)

        try:
            validation = validate_sql_query(sql, max_rows=max_rows)
        except SQLValidationError as err:
            self.audit.log_event(
                "TEXT_TO_SQL_BLOCKED",
                actor=actor,
                role=role,
                resource="sql_validator",
                outcome="BLOCKED",
                details={"reason": str(err), "sql_preview": sql[:160]},
            )
            raise

        pg_engine = self._get_readonly_pg_engine()
        backend = "postgresql_readonly"
        df = pd.DataFrame()

        if pg_engine is not None:
            try:
                with pg_engine.connect() as conn:
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(
                        text(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT_MS}'")
                    )
                    df = pd.read_sql_query(text(validation.normalized_sql), conn)
            except Exception:
                pg_engine = None
            finally:
                if pg_engine is not None:
                    pg_engine.dispose()

        if pg_engine is None:
            backend = "local_sqlite_readonly"
            try:
                df = self._execute_local_sqlite_mirror(validation.normalized_sql)
            except Exception as exc:
                self.audit.log_event(
                    "TEXT_TO_SQL_ERROR",
                    actor=actor,
                    role=role,
                    resource=",".join(validation.referenced_tables),
                    outcome="ERROR",
                    details={"error": sanitize_error_message(exc, "Query")},
                )
                raise RuntimeError(
                    sanitize_error_message(exc, "Read-only query execution")
                ) from exc

        masked_df = mask_dataframe_pii(df)
        self.audit.log_event(
            "TEXT_TO_SQL_EXECUTED",
            actor=actor,
            role=role,
            resource=",".join(validation.referenced_tables),
            outcome="SUCCESS",
            details={
                "backend": backend,
                "row_count": len(masked_df),
                "limit": validation.applied_limit,
            },
        )

        explanation = (
            f"Executed validated read-only SELECT query against "
            f"{', '.join(validation.referenced_tables)} via `{backend}` "
            f"(returned {len(masked_df)} row(s), capped at {validation.applied_limit})."
        )
        return TextToSQLResult(
            question=question,
            sql=validation.normalized_sql,
            dataframe=masked_df,
            backend=backend,
            explanation=explanation,
            row_count=len(masked_df),
        )
