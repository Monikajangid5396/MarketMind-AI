
from datetime import timedelta
import os
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
from sqlalchemy import text
import streamlit as st

from db import engine, get_data, test_connection


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MarketMind AI | Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# PROFESSIONAL UI + 3D ANIMATIONS
# =====================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --cyan: #38D9F5;
    --blue: #648BFF;
    --purple: #A78BFA;
    --text: #F1F5F9;
    --muted: #8FA3BD;
    --border: rgba(105,160,230,0.19);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 5%, rgba(37,99,235,0.13), transparent 35%),
        radial-gradient(ellipse at 90% 30%, rgba(124,58,237,0.10), transparent 35%),
        linear-gradient(135deg, #080D19, #0B1425 55%, #080D19);
    color: var(--text);
}

div[data-testid="stDecoration"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.75rem !important;
    border: none !important;
    box-shadow: none !important;
}

.stAppViewContainer,
[data-testid="stMain"],
[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding: 1.4rem 2.5rem 3rem 2.5rem !important;
    position: relative;
    z-index: 1;
}

.stApp::before {
    content: "";
    position: fixed;
    width: 360px;
    height: 360px;
    top: 10%;
    right: -160px;
    border-radius: 50%;
    background: rgba(56,217,245,0.07);
    filter: blur(100px);
    pointer-events: none;
    z-index: 0;
    animation: ambientFloat 12s ease-in-out infinite alternate;
}

.stApp::after {
    content: "";
    position: fixed;
    width: 300px;
    height: 300px;
    bottom: -120px;
    left: 25%;
    border-radius: 50%;
    background: rgba(124,58,237,0.08);
    filter: blur(100px);
    pointer-events: none;
    z-index: 0;
    animation: ambientFloat 15s ease-in-out infinite alternate-reverse;
}

@keyframes ambientFloat {
    from {
        transform: translate3d(0,0,0) scale(1);
    }
    to {
        transform: translate3d(-45px,35px,0) scale(1.2);
    }
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#101B2E,#0A1221) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #C4D3E7 !important;
}

[data-testid="stSidebar"] .stRadio label {
    font-size: 13px;
    font-weight: 500;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    letter-spacing: -0.5px;
}

p {
    color: var(--muted);
}

.hero-title {
    font-size: 35px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 0;
    background: linear-gradient(90deg,#FFFFFF,#8DEBFF,#9C9EFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 13px;
    color: #8FA3BD;
    margin-top: 8px;
}

.eyebrow {
    font-size: 10px;
    color: var(--cyan);
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 8px;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 9px 15px;
    margin: 20px 0;
    background: rgba(16,185,129,0.09);
    border: 1px solid rgba(52,211,153,0.27);
    border-radius: 30px;
    color: #6EE7B7;
    font-size: 11px;
    font-weight: 600;
}

.status-dot {
    width: 7px;
    height: 7px;
    background: #34D399;
    border-radius: 50%;
    box-shadow: 0 0 10px #34D399;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%,100% { opacity: 1; }
    50% { opacity: 0.4; }
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(25,43,69,0.96),
        rgba(14,26,45,0.96)
    ) !important;
    border: 1px solid rgba(104,165,226,0.23);
    border-radius: 16px;
    padding: 22px 20px;
    min-height: 115px;
    box-shadow:
        0 12px 30px rgba(0,0,0,0.20),
        inset 0 1px 0 rgba(255,255,255,0.06);
    transition: all 0.35s ease;
}

div[data-testid="stMetric"]:hover {
    transform: perspective(900px) rotateX(3deg) translateY(-7px);
    border-color: rgba(56,217,245,0.65);
    box-shadow:
        0 18px 38px rgba(0,0,0,0.35),
        0 0 24px rgba(56,217,245,0.10);
}

[data-testid="stMetricLabel"] {
    color: #9EB2CB !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

.section-heading {
    font-size: 17px;
    font-weight: 700;
    color: #E8F1FF;
    margin: 10px 0 14px 0;
}

.panel-note {
    color: #8297B2;
    font-size: 11px;
    margin-top: -8px;
    margin-bottom: 10px;
}

[data-testid="stPlotlyChart"] {
    background: rgba(17,28,48,0.50);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 8px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.12);
    transition: all 0.3s ease;
}

[data-testid="stPlotlyChart"]:hover {
    border-color: rgba(56,217,245,0.4);
    transform: translateY(-3px);
}

hr {
    border-color: rgba(105,160,230,0.15) !important;
    margin: 25px 0 !important;
}

[data-testid="stDateInput"] input {
    background: #111F35 !important;
    border: 1px solid #304664 !important;
    border-radius: 9px !important;
    color: white !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

.stButton button {
    background: linear-gradient(100deg,#2563EB,#06B6D4);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    transition: all 0.3s ease;
}

.stButton button:hover {
    box-shadow: 0 0 22px rgba(56,217,245,0.28);
    transform: translateY(-2px);
}

@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding: 1rem !important;
    }

    .hero-title {
        font-size: 26px;
    }

    div[data-testid="stMetric"] {
        padding: 14px;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}

</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# PLOTLY THEME
# =====================================================


def style_chart(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#B9C9DF", size=11),
        margin=dict(l=15, r=15, t=30, b=15),
        hoverlabel=dict(
            bgcolor="#17263D",
            bordercolor="#38D9F5",
            font=dict(color="white", family="Inter"),
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            linecolor="rgba(140,170,210,0.15)",
        ),
        yaxis=dict(
            gridcolor="rgba(140,170,210,0.10)",
            zeroline=False,
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    )
    return fig


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    db_ok = False
    try:
        db_ok = bool(test_connection())
    except Exception:
        db_ok = False

    status_badge = (
        '<div style="margin-top:16px;display:inline-block;padding:6px 11px;'
        'border-radius:20px;background:rgba(34,211,238,0.10);'
        'border:1px solid rgba(34,211,238,0.25);color:#67E8F9;'
        'font-size:9px;font-weight:600;">SYSTEM ONLINE</div>'
        if db_ok
        else '<div style="margin-top:16px;display:inline-block;padding:6px 11px;'
        'border-radius:20px;background:rgba(248,113,113,0.12);'
        'border:1px solid rgba(248,113,113,0.30);color:#FCA5A5;'
        'font-size:9px;font-weight:600;">DB CHECK NEEDED</div>'
    )

    st.markdown(
        f"""
        <div style="
            padding: 20px 10px 25px 10px;
            border-bottom: 1px solid rgba(148,163,184,0.18);
            margin-bottom: 25px;
        ">
            <div style="font-size:32px;margin-bottom:12px;"></div>
            <div style="
                font-size:22px;
                font-weight:800;
                color:#F8FAFC;
                letter-spacing:-0.7px;
            ">
                MarketMind <span style="color:#38D9F5;">AI</span>
            </div>
            <div style="
                font-size:9px;
                color:#94A3B8;
                letter-spacing:1.5px;
                margin-top:8px;
                font-weight:600;
            ">
                INTELLIGENT BUSINESS PLATFORM
            </div>
            {status_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="
            font-size:10px;
            color:#38D9F5;
            font-weight:800;
            letter-spacing:2px;
            margin-bottom:12px;
        ">
            WORKSPACE
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Executive Overview",
            "Sales Analytics",
            "Sales Forecasting",
            "Customer Insights",
            "Product Performance",
            "Delivery Performance",
        ],
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.divider()

    st.markdown(
        """
        <div style="
            font-size:10px;
            color:#38D9F5;
            font-weight:800;
            letter-spacing:2px;
            margin-bottom:12px;
        ">
            DATA PLATFORM
        </div>

        <div style="
            font-size:11px;
            color:#A3B4C9;
            line-height:2.3;
        ">
            PostgreSQL Database<br>
            dbt Transformation Layer<br>
            Streamlit Analytics
        </div>

        <div style="
            margin-top:30px;
            padding-top:15px;
            border-top:1px solid rgba(148,163,184,0.18);
            font-size:9px;
            color:#64748B;
            letter-spacing:1px;
        ">
            MARKETMIND AI | VERSION 1.0
        </div>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# EXECUTIVE OVERVIEW
# =====================================================

if page == "Executive Overview":
    st.markdown("## Executive Overview")
    st.caption("A real-time view of your business performance and key metrics.")

    try:
        sales = get_data(
            """
            SELECT
                COUNT(DISTINCT order_id) AS total_orders,
                COALESCE(SUM(total_product_value), 0) AS total_revenue,
                COALESCE(AVG(total_product_value), 0) AS avg_order_value
            FROM dbt_dev.fct_sales
            """
        )

        customers = get_data(
            """
            SELECT COUNT(*) AS total_customers
            FROM dbt_dev.dim_customers
            """
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TOTAL ORDERS", f"{int(sales.iloc[0]['total_orders']):,}")
        c2.metric("TOTAL REVENUE", f"R${float(sales.iloc[0]['total_revenue']):,.2f}")
        c3.metric(" AVG. ORDER VALUE", f"R${float(sales.iloc[0]['avg_order_value']):,.2f}")
        c4.metric("TOTAL CUSTOMERS", f"{int(customers.iloc[0]['total_customers']):,}")

        st.divider()

        monthly_revenue = get_data(
            """
            SELECT
                DATE_TRUNC('month', order_purchase_timestamp) AS month,
                SUM(total_product_value) AS revenue
            FROM dbt_dev.fct_sales
            WHERE order_purchase_timestamp IS NOT NULL
            GROUP BY 1
            ORDER BY 1
            """
        )

        order_status = get_data(
            """
            SELECT
                order_status,
                COUNT(DISTINCT order_id) AS total_orders
            FROM dbt_dev.fct_sales
            GROUP BY order_status
            ORDER BY total_orders DESC
            """
        )

        left, right = st.columns([1.8, 1])

        with left:
            st.markdown('<div class="section-heading">Revenue Performance</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-note">Monthly revenue trend across the business</div>', unsafe_allow_html=True)

            if not monthly_revenue.empty:
                fig = px.area(
                    monthly_revenue,
                    x="month",
                    y="revenue",
                    markers=True,
                    labels={"month": "Month", "revenue": "Revenue (R$)"},
                )
                fig.update_traces(
                    line=dict(color="#38D9F5", width=3),
                    fillcolor="rgba(56,217,245,0.10)",
                    marker=dict(size=5, color="#A78BFA"),
                )
                fig = style_chart(fig, 380)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No monthly revenue data available.")

        with right:
            st.markdown('<div class="section-heading">Order Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-note">Orders by current status</div>', unsafe_allow_html=True)

            if not order_status.empty:
                fig = px.pie(
                    order_status,
                    names="order_status",
                    values="total_orders",
                    hole=0.70,
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent",
                    marker=dict(line=dict(color="#0B1120", width=3)),
                )
                fig = style_chart(fig, 380)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No order status data available.")

        st.divider()

        st.markdown(
            '<div class="section-heading">Order Status Details</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            order_status,
            width="stretch",
            hide_index=True,
            column_config={
                "order_status": st.column_config.TextColumn(
                    "Order Status"
                ),
                "total_orders": st.column_config.NumberColumn(
                    "Total Orders",
                    format="%d"
                )
            }
        )

    except Exception as e:
        st.error(f"Unable to load executive overview: {e}")


# =====================================================
# SALES ANALYTICS
# =====================================================

elif page == "Sales Analytics":
    st.markdown("## Sales Analytics")
    st.caption("Explore revenue, order trends and payment performance.")

    min_dt = pd.to_datetime("2016-09-04").date()
    max_dt = pd.to_datetime("2018-10-17").date()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=min_dt, min_value=min_dt, max_value=max_dt)
    with col2:
        end_date = st.date_input("End Date", value=max_dt, min_value=min_dt, max_value=max_dt)

    if start_date > end_date:
        st.error("Start Date cannot be after End Date.")
    else:
        try:
            params = {
                "start_date": start_date,
                "end_exclusive": end_date + timedelta(days=1),
            }

            with engine.connect() as connection:
                summary = pd.read_sql(
                    text(
                        """
                        SELECT
                            COUNT(DISTINCT order_id) AS total_orders,
                            COALESCE(SUM(total_product_value), 0) AS revenue,
                            COALESCE(AVG(total_product_value), 0) AS avg_order_value
                        FROM dbt_dev.fct_sales
                        WHERE order_purchase_timestamp >= :start_date
                          AND order_purchase_timestamp < :end_exclusive
                        """
                    ),
                    connection,
                    params=params,
                )

                monthly = pd.read_sql(
                    text(
                        """
                        SELECT
                            DATE_TRUNC('month', order_purchase_timestamp) AS month,
                            SUM(total_product_value) AS revenue
                        FROM dbt_dev.fct_sales
                        WHERE order_purchase_timestamp >= :start_date
                          AND order_purchase_timestamp < :end_exclusive
                        GROUP BY 1
                        ORDER BY 1
                        """
                    ),
                    connection,
                    params=params,
                )

                payments = pd.read_sql(
                    text(
                        """
                        SELECT
                            p.payment_type,
                            COUNT(DISTINCT p.order_id) AS total_orders,
                            SUM(p.payment_value) AS payment_revenue
                        FROM dbt_dev.stg_payments p
                        INNER JOIN dbt_dev.fct_sales s
                            ON p.order_id = s.order_id
                        WHERE s.order_purchase_timestamp >= :start_date
                          AND s.order_purchase_timestamp < :end_exclusive
                        GROUP BY p.payment_type
                        ORDER BY payment_revenue DESC
                        """
                    ),
                    connection,
                    params=params,
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("TOTAL ORDERS", f"{int(summary.iloc[0]['total_orders']):,}")
            c2.metric("TOTAL REVENUE", f"R${float(summary.iloc[0]['revenue']):,.2f}")
            c3.metric(" AVG. ORDER VALUE", f"R${float(summary.iloc[0]['avg_order_value']):,.2f}")

            st.divider()

            left, right = st.columns([1.7, 1])

            with left:
                st.markdown(
                    '<div class="section-heading">Monthly Revenue Performance</div>',
                    unsafe_allow_html=True,
                )
                if not monthly.empty:
                    fig = px.area(
                        monthly,
                        x="month",
                        y="revenue",
                        labels={"month": "Month", "revenue": "Revenue (R$)"},
                    )
                    fig.update_traces(
                        line=dict(color="#38D9F5", width=3),
                        fillcolor="rgba(56,217,245,0.12)",
                    )
                    fig = style_chart(fig, 380)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No monthly revenue data for the selected date range.")

            with right:
                st.markdown(
                    '<div class="section-heading">Payment Distribution</div>',
                    unsafe_allow_html=True,
                )
                if not payments.empty:
                    fig = px.pie(
                        payments,
                        names="payment_type",
                        values="payment_revenue",
                        hole=0.68,
                    )
                    fig.update_traces(
                        textposition="inside",
                        textinfo="percent",
                        marker=dict(line=dict(color="#0B1120", width=3)),
                    )
                    fig = style_chart(fig, 380)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No payment data for the selected date range.")

            st.divider()

            st.markdown(
                '<div class="section-heading">Payment Method Details</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(payments, width="stretch", hide_index=True)

        except Exception as e:
            st.error(f"Unable to load sales analytics: {e}")


elif page == "Sales Forecasting":
    st.markdown("## Sales Forecasting")
    st.caption(
        "Monthly revenue forecasting using a configurable moving average."
    )

    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
        / "monthly_sales.csv"
    )

    try:
        forecast_data = pd.read_csv(
            data_path,
            parse_dates=["month"]
        )

        forecast_data = (
            forecast_data
            .sort_values("month")
            .reset_index(drop=True)
        )

        forecast_data["monthly_revenue"] = pd.to_numeric(
            forecast_data["monthly_revenue"],
            errors="coerce"
        )

        forecast_data = forecast_data.dropna(
            subset=["month", "monthly_revenue"]
        )

        if len(forecast_data) < 3:
            st.warning(
                "At least 3 months of historical data are required."
            )

        else:
            st.markdown("### Forecast Configuration")

            col1, col2 = st.columns(2)

            with col1:
                forecast_horizon = st.selectbox(
                    "Forecast Horizon",
                    options=[3, 6, 12],
                    index=0,
                    format_func=lambda x: f"{x} Months"
                )

            with col2:
                window_size = st.selectbox(
                    "Moving Average Window",
                    options=[3, 4, 6, 12],
                    index=0,
                    format_func=lambda x: f"{x} Months"
                )

            history = forecast_data[
                "monthly_revenue"
            ].astype(float).tolist()

            last_month = forecast_data["month"].max()

            forecast_rows = []

            for step in range(1, forecast_horizon + 1):

                recent_values = history[-window_size:]

                prediction = max(
                    0,
                    sum(recent_values) / len(recent_values)
                )

                next_month = last_month + pd.DateOffset(
                    months=step
                )

                forecast_rows.append({
                    "month": next_month,
                    "forecast_revenue": prediction
                })

                history.append(prediction)

            forecast_df = pd.DataFrame(forecast_rows)

            latest_revenue = forecast_data[
                "monthly_revenue"
            ].iloc[-1]

            next_forecast = forecast_df[
                "forecast_revenue"
            ].iloc[0]

            average_forecast = forecast_df[
                "forecast_revenue"
            ].mean()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Latest Historical Revenue",
                f"R${latest_revenue:,.0f}"
            )

            col2.metric(
                "Next Month Forecast",
                f"R${next_forecast:,.0f}"
            )

            col3.metric(
                f"Average {forecast_horizon}-Month Forecast",
                f"R${average_forecast:,.0f}"
            )

            st.markdown("### Historical Revenue vs Forecast")

            actual_plot = forecast_data[
                ["month", "monthly_revenue"]
            ].rename(
                columns={"monthly_revenue": "revenue"}
            )

            actual_plot["series"] = "Historical Revenue"

            future_plot = forecast_df[
                ["month", "forecast_revenue"]
            ].rename(
                columns={"forecast_revenue": "revenue"}
            )

            future_plot["series"] = "Forecast Revenue"

            plot_df = pd.concat(
                [actual_plot, future_plot],
                ignore_index=True
            )

            fig = px.line(
                plot_df,
                x="month",
                y="revenue",
                color="series",
                markers=True,
                title="Interactive Monthly Sales Revenue Forecast"
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Revenue (R$)",
                hovermode="x unified"
            )

            fig = style_chart(fig)

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.markdown("### Forecast Details")

            display_forecast = forecast_df.copy()

            display_forecast["month"] = (
                display_forecast["month"].dt.strftime("%B %Y")
            )

            display_forecast["forecast_revenue"] = (
                display_forecast["forecast_revenue"].map(
                    lambda value: f"R${value:,.2f}"
                )
            )

            display_forecast.columns = [
                "Forecast Month",
                "Predicted Revenue"
            ]

            st.dataframe(
                display_forecast,
                hide_index=True,
                width="stretch"
            )

            csv_data = forecast_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Forecast CSV",
                data=csv_data,
                file_name="marketmind_sales_forecast.csv",
                mime="text/csv"
            )

            st.info(
                f"Method: Recursive {window_size}-month moving average. "
                "Each forecast uses the previous actual or predicted months."
            )

            historical_end = forecast_data["month"].max().strftime(
                "%B %Y"
            )

            st.warning(
                f"Dataset limitation: Historical data ends in {historical_end}. "
                "These are historical demonstration forecasts, not "
                "real-time business predictions."
            )
            
            # ---------------------------------------------
            # MODEL PERFORMANCE EVALUATION
            # ---------------------------------------------

            st.divider()
            st.markdown("### Model Performance Evaluation")

            evaluation_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "processed"
                / "moving_average_evaluation.csv"
            )

            try:
                evaluation_data = pd.read_csv(
                    evaluation_path,
                    parse_dates=["month"]
                )

                required_columns = [
                    "month",
                    "actual_revenue",
                    "moving_average",
                    "baseline"
                ]

                if not all(
                    column in evaluation_data.columns
                    for column in required_columns
                ):
                    st.error(
                        "Model evaluation CSV has an invalid structure."
                    )

                else:
                    evaluation_data = evaluation_data.dropna(
                        subset=required_columns
                    )

                    if evaluation_data.empty:
                        st.warning(
                            "No valid model evaluation records available."
                        )

                    else:
                        actual = evaluation_data[
                            "actual_revenue"
                        ].astype(float)

                        moving_predictions = evaluation_data[
                            "moving_average"
                        ].astype(float)

                        baseline_predictions = evaluation_data[
                            "baseline"
                        ].astype(float)

                        def calculate_metrics(actual, predicted):
                            errors = actual - predicted

                            mae = errors.abs().mean()

                            rmse = (
                                (errors ** 2).mean()
                            ) ** 0.5

                            non_zero = actual != 0

                            mape = (
                                (
                                    errors[non_zero].abs()
                                    / actual[non_zero].abs()
                                ).mean() * 100
                                if non_zero.any()
                                else float("nan")
                            )

                            return mae, rmse, mape

                        moving_metrics = calculate_metrics(
                            actual,
                            moving_predictions
                        )

                        baseline_metrics = calculate_metrics(
                            actual,
                            baseline_predictions
                        )

                        metrics_df = pd.DataFrame({
                            "Model": [
                                "Moving Average",
                                "Naive Baseline"
                            ],
                            "MAE (R$)": [
                                moving_metrics[0],
                                baseline_metrics[0]
                            ],
                            "RMSE (R$)": [
                                moving_metrics[1],
                                baseline_metrics[1]
                            ],
                            "MAPE (%)": [
                                moving_metrics[2],
                                baseline_metrics[2]
                            ]
                        })

                        best_model = metrics_df.loc[
                            metrics_df["MAPE (%)"].idxmin()
                        ]

                        st.success(
                            f"Best Performing Model: {best_model['Model']} "
                            f"with MAPE of {best_model['MAPE (%)']:.2f}%"
                        )

                        st.caption(
                            f"Evaluation period: "
                            f"{evaluation_data['month'].min():%B %Y} "
                            f"to {evaluation_data['month'].max():%B %Y} "
                            f"({len(evaluation_data)} test months)"
                        )

                        st.markdown("#### Moving Average Performance")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "MAE",
                            f"R${moving_metrics[0]:,.2f}"
                        )

                        col2.metric(
                            "RMSE",
                            f"R${moving_metrics[1]:,.2f}"
                        )

                        col3.metric(
                            "MAPE",
                            f"{moving_metrics[2]:.2f}%"
                        )

                        st.markdown("#### Model Error Comparison")

                        comparison_fig = px.bar(
                            metrics_df,
                            x="Model",
                            y="MAPE (%)",
                            color="Model",
                            text="MAPE (%)",
                            title="MAPE Comparison: Moving Average vs Naive Baseline"
                        )

                        comparison_fig.update_layout(
                            xaxis_title="Forecasting Model",
                            yaxis_title="MAPE (%)"
                        )

                        comparison_fig = style_chart(
                            comparison_fig
                        )

                        st.plotly_chart(
                            comparison_fig,
                            width="stretch"
                        )

                        st.markdown("#### Actual vs Predicted Revenue")

                        prediction_plot = evaluation_data.melt(
                            id_vars=["month"],
                            value_vars=[
                                "actual_revenue",
                                "moving_average",
                                "baseline"
                            ],
                            var_name="series",
                            value_name="revenue"
                        )

                        prediction_plot["series"] = (
                            prediction_plot["series"].map({
                                "actual_revenue": "Actual Revenue",
                                "moving_average": "Moving Average",
                                "baseline": "Naive Baseline"
                            })
                        )

                        prediction_fig = px.line(
                            prediction_plot,
                            x="month",
                            y="revenue",
                            color="series",
                            markers=True,
                            title="Actual Revenue vs Model Predictions"
                        )

                        prediction_fig.update_layout(
                            xaxis_title="Month",
                            yaxis_title="Revenue (R$)",
                            hovermode="x unified"
                        )

                        prediction_fig = style_chart(
                            prediction_fig
                        )

                        st.plotly_chart(
                            prediction_fig,
                            width="stretch"
                        )

                        st.markdown("#### Detailed Model Metrics")

                        st.dataframe(
                            metrics_df.round(2),
                            hide_index=True,
                            width="stretch"
                        )

            except FileNotFoundError:
                st.warning(
                    "Model evaluation file not found. "
                    "Run scripts/evaluate_moving_average.py first."
                )

            except Exception as evaluation_error:
                st.error(
                    f"Unable to load model evaluation: {evaluation_error}"
                )

            # ---------------------------------------------
            # ADVANCED FORECASTING MODEL COMPARISON
            # ---------------------------------------------

            st.divider()
            st.markdown("### Advanced Forecasting Model Comparison")

            comparison_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "processed"
                / "forecast_model_comparison.csv"
            )

            try:
                comparison_data = pd.read_csv(comparison_path)

                required_columns = [
                    "Model",
                    "MAE",
                    "RMSE",
                    "MAPE"
                ]

                if not all(
                    col in comparison_data.columns
                    for col in required_columns
                ):
                    st.error(
                        "Advanced model comparison file has an invalid structure."
                    )

                elif comparison_data.empty:
                    st.warning(
                        "No advanced forecasting results available."
                    )

                else:
                    comparison_data = comparison_data.dropna(
                        subset=required_columns
                    )

                    if comparison_data.empty:
                        st.warning(
                            "No valid model comparison records available."
                        )

                    else:
                        best_model = comparison_data.loc[
                            comparison_data["MAPE"].idxmin()
                        ]

                        st.success(
                            f"Best Model: {best_model['Model']} "
                            f"| MAPE: {best_model['MAPE']:.2f}%"
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Best Model MAE",
                            f"R${best_model['MAE']:,.2f}"
                        )

                        col2.metric(
                            "Best Model RMSE",
                            f"R${best_model['RMSE']:,.2f}"
                        )

                        col3.metric(
                            "Best Model MAPE",
                            f"{best_model['MAPE']:.2f}%"
                        )

                        st.markdown("#### Model MAPE Comparison")

                        comparison_fig = px.bar(
                            comparison_data,
                            x="Model",
                            y="MAPE",
                            color="Model",
                            text="MAPE",
                            title="Forecasting Model Performance Comparison"
                        )

                        comparison_fig.update_layout(
                            xaxis_title="Forecasting Method",
                            yaxis_title="MAPE (%)"
                        )

                        comparison_fig = style_chart(
                            comparison_fig
                        )

                        st.plotly_chart(
                            comparison_fig,
                            width="stretch"
                        )

                        st.markdown("#### Detailed Advanced Model Metrics")

                        display_metrics = comparison_data.copy()

                        display_metrics.columns = [
                            "Forecasting Model",
                            "MAE (R$)",
                            "RMSE (R$)",
                            "MAPE (%)"
                        ]

                        st.dataframe(
                            display_metrics.round(2),
                            hide_index=True,
                            width="stretch"
                        )

                        # ---------------------------------------------
                        # TIME SERIES CROSS-VALIDATION DASHBOARD
                        # ---------------------------------------------

                        st.divider()
                        st.markdown(
                            "### Time Series Cross-Validation"
                        )

                        st.caption(
                            "Expanding-window evaluation across "
                            "12 monthly validation folds."
                        )

                        cv_path = (
                            Path(__file__).resolve().parent.parent
                            / "data"
                            / "processed"
                            / "forecast_cross_validation.csv"
                        )

                        try:
                            cv_data = pd.read_csv(
                                cv_path,
                                parse_dates=["Validation Month"]
                            )

                            required_cv_columns = [
                                "Validation Month",
                                "Training Months",
                                "Model",
                                "Actual Revenue",
                                "Predicted Revenue",
                                "Absolute Error"
                            ]

                            if not all(
                                col in cv_data.columns
                                for col in required_cv_columns
                            ):
                                st.error(
                                    "Cross-validation file has an "
                                    "invalid structure."
                                )

                            elif cv_data.empty:
                                st.warning(
                                    "No cross-validation results available."
                                )

                            else:
                                cv_data = cv_data.dropna(
                                    subset=required_cv_columns
                                )

                                if cv_data.empty:
                                    st.warning(
                                        "No valid cross-validation records."
                                    )
                                else:
                                    cv_summary = (
                                        cv_data.groupby("Model")
                                        .agg(
                                            MAE=("Absolute Error", "mean"),
                                            RMSE=(
                                                "Absolute Error",
                                                lambda x: np.sqrt(
                                                    np.mean(x ** 2)
                                                )
                                            ),
                                            Validation_Folds=(
                                                "Validation Month",
                                                "nunique"
                                            )
                                        )
                                        .reset_index()
                                        .sort_values("MAE")
                                    )

                                    st.markdown(
                                        "#### Cross-Validation "
                                        "Model Comparison"
                                    )

                                    cv_col1, cv_col2 = st.columns(2)

                                    with cv_col1:
                                        st.markdown("**MAE Comparison**")

                                        cv_mae_fig = px.bar(
                                            cv_summary.sort_values("MAE"),
                                            x="MAE",
                                            y="Model",
                                            orientation="h",
                                            labels={
                                                "MAE": "MAE (R$)",
                                                "Model": "Forecasting Model"
                                            }
                                        )

                                        cv_mae_fig = style_chart(
                                            cv_mae_fig
                                        )

                                        st.plotly_chart(
                                            cv_mae_fig,
                                            width="stretch",
                                            key="cv_mae_chart"
                                        )

                                    with cv_col2:
                                        st.markdown("**RMSE Comparison**")

                                        cv_rmse_fig = px.bar(
                                            cv_summary.sort_values("RMSE"),
                                            x="RMSE",
                                            y="Model",
                                            orientation="h",
                                            labels={
                                                "RMSE": "RMSE (R$)",
                                                "Model": "Forecasting Model"
                                            }
                                        )

                                        cv_rmse_fig = style_chart(
                                            cv_rmse_fig
                                        )

                                        st.plotly_chart(
                                            cv_rmse_fig,
                                            width="stretch",
                                            key="cv_rmse_chart"
                                        )

                                    st.markdown(
                                        "#### Cross-Validation Metrics"
                                    )

                                    cv_display = cv_summary.copy()

                                    cv_display.columns = [
                                        "Forecasting Model",
                                        "MAE (R$)",
                                        "RMSE (R$)",
                                        "Validation Folds"
                                    ]

                                    st.dataframe(
                                        cv_display.round(2),
                                        hide_index=True,
                                        width="stretch"
                                    )

                                    st.markdown(
                                        "#### Dynamic Best Model Selection"
                                    )

                                    selection_metric = st.selectbox(
                                        "Select Evaluation Metric",
                                        ["MAE", "RMSE"],
                                        key="best_model_metric"
                                    )

                                    best_model_row = cv_summary.loc[
                                        cv_summary[selection_metric].idxmin()
                                    ]

                                    best_model_name = best_model_row["Model"]
                                    best_model_error = best_model_row[
                                        selection_metric
                                    ]

                                    st.success(
                                        f"Recommended Model: {best_model_name}"
                                    )

                                    st.metric(
                                        f"Best Cross-Validation {selection_metric}",
                                        f"R$ {best_model_error:,.2f}"
                                    )

                                    st.markdown(
                                        "#### Month-wise Actual vs Predicted Revenue"
                                    )

                                    selected_cv_model = st.selectbox(
                                        "Select Forecasting Model",
                                        cv_data["Model"].unique(),
                                        key="cv_model_selector"
                                    )

                                    selected_cv_data = cv_data[
                                        cv_data["Model"] == selected_cv_model
                                    ]

                                    cv_month_fig = px.line(
                                        selected_cv_data,
                                        x="Validation Month",
                                        y=[
                                            "Actual Revenue",
                                            "Predicted Revenue"
                                        ],
                                        markers=True,
                                        labels={
                                            "value": "Revenue (R$)",
                                            "Validation Month": "Month",
                                            "variable": "Revenue Type"
                                        }
                                    )

                                    cv_month_fig = style_chart(
                                        cv_month_fig
                                    )

                                    st.plotly_chart(
                                        cv_month_fig,
                                        width="stretch",
                                        key="cv_monthly_chart"
                                    )

                                    st.caption(
                                        "Uses 12 expanding-window "
                                        "one-month-ahead validation folds. "
                                        "Results are exploratory due to "
                                        "the limited 24-month dataset."
                                    )

                        except FileNotFoundError:
                            st.warning(
                                "Cross-validation file not found. "
                                "Run scripts/evaluate_holt_winters.py first."
                            )

                        except Exception as cv_error:
                            st.error(
                                "Unable to load cross-validation results: "
                                f"{cv_error}"
                            )

                        

                        # ---------------------------------------------
                        # RESIDUAL ANALYSIS DASHBOARD
                        # ---------------------------------------------

                        st.divider()
                        st.markdown("### Forecast Residual Analysis")

                        residual_path = (
                            Path(__file__).resolve().parent.parent
                            / "data"
                            / "processed"
                            / "forecast_residual_analysis.csv"
                        )

                        residual_metrics_path = (
                            Path(__file__).resolve().parent.parent
                            / "data"
                            / "processed"
                            / "residual_summary_metrics.csv"
                        )

                        try:
                            residual_data = pd.read_csv(
                                residual_path,
                                parse_dates=["month"]
                            )

                            residual_metrics = pd.read_csv(
                                residual_metrics_path
                            )
                            acf_path = (
                               Path(__file__).resolve().parent.parent
                               / "data"
                               / "processed"
                               / "forecast_acf_analysis.csv"
                            )

                            acf_data = pd.read_csv(acf_path)

                            # ACTUAL VS PREDICTED
                            st.markdown(
                                "#### Actual vs Predicted Revenue"
                            )

                            prediction_comparison = residual_data[
                                [
                                    "month",
                                    "actual_revenue",
                                    "moving_average_predicted"
                                ]
                            ].melt(
                                id_vars="month",
                                var_name="Revenue Type",
                                value_name="Revenue"
                            )

                            prediction_comparison["Revenue Type"] = (
                                prediction_comparison["Revenue Type"].map({
                                    "actual_revenue": "Actual Revenue",
                                    "moving_average_predicted":
                                        "Moving Average Prediction"
                                })
                            )

                            prediction_fig = px.line(
                                prediction_comparison,
                                x="month",
                                y="Revenue",
                                color="Revenue Type",
                                markers=True,
                                title="Actual vs Moving Average Predictions"
                            )

                            prediction_fig.update_layout(
                                xaxis_title="Month",
                                yaxis_title="Revenue (R$)"
                            )

                            prediction_fig = style_chart(
                                prediction_fig,
                                400
                            )

                            st.plotly_chart(
                                prediction_fig,
                                width="stretch"
                            )

                            # RESIDUAL DISTRIBUTION
                            st.markdown(
                                "#### Moving Average Residual Distribution"
                            )

                            residual_fig = px.histogram(
                                residual_data,
                                x="moving_average_residual",
                                nbins=6,
                                title="Distribution of Forecast Errors"
                            )

                            residual_fig.update_layout(
                                xaxis_title="Residual (R$)",
                                yaxis_title="Frequency"
                            )

                            residual_fig = style_chart(
                                residual_fig,
                                350
                            )

                            st.plotly_chart(
                                residual_fig,
                                width="stretch"
                            )

                            # MODEL-WISE RESIDUAL COMPARISON
                            st.markdown(
                                "#### Model-wise Mean Residual Comparison"
                            )

                            residual_fig = px.bar(
                                residual_metrics,
                                x="Model",
                                y="Mean Residual",
                                color="Model",
                                title="Average Residual by Forecasting Model"
                            )

                            residual_fig.update_layout(
                                xaxis_title="Forecasting Model",
                                yaxis_title="Mean Residual (R$)"
                            )

                            residual_fig = style_chart(
                                residual_fig,
                                400
                            )

                            st.plotly_chart(
                                residual_fig,
                                width="stretch"
                            )

                            # RESIDUAL SUMMARY TABLE
                            st.markdown(
                                "#### Detailed Residual Metrics"
                            )

                            st.dataframe(
                                residual_metrics.round(2),
                                hide_index=True,
                                width="stretch"
                            )
                            
                            # ---------------------------------------------
                            # RESIDUAL AUTOCORRELATION ANALYSIS
                            # ---------------------------------------------

                            st.divider()

                            st.markdown("#### Residual Autocorrelation (ACF)")

                            acf_fig = px.line(
                                acf_data[acf_data["Lag"] > 0],
                                x="Lag",
                                y="Autocorrelation",
                                color="Model",
                                markers=True,
                                title="Residual Autocorrelation by Forecasting Model",
                                labels={
                                    "Lag": "Time Lag (Months)",
                                    "Autocorrelation": "Autocorrelation",
                                    "Model": "Forecasting Model"
                                }
                            )

                            acf_fig.add_hline(
                                y=0,
                                line_dash="dash",
                                line_color="gray"
                            )

                            acf_fig.update_layout(
                                height=450,
                                hovermode="x unified"
                            )

                            acf_fig = style_chart(acf_fig, 450)

                            st.plotly_chart(
                                acf_fig,
                                key="forecast_residual_acf_chart",
                                width="stretch"
                            )

                            st.caption(
                                "Exploratory diagnostic only: ACF is calculated "
                                "from six monthly test residuals. This sample is "
                                "too small for reliable statistical conclusions."
                            )


                        except FileNotFoundError:
                            st.warning(
                                "Residual analysis files not found. "
                                "Run scripts/evaluate_holt_winters.py first."
                            )

                        except Exception as residual_error:
                            st.error(
                                f"Unable to load residual analysis: "
                                f"{residual_error}"
                            )

                        st.caption(
                            "Evaluation uses a six-month historical holdout "
                            "period from March 2018 to August 2018. "
                            "Results do not guarantee future accuracy."
                        )

            except FileNotFoundError:
                st.warning(
                    "Advanced comparison file not found. "
                    "Run scripts/evaluate_holt_winters.py first."
                )

            except Exception as comparison_error:
                st.error(
                    f"Unable to load advanced model comparison: "
                    f"{comparison_error}"
                )

    except FileNotFoundError:
        st.error(
            "Monthly sales dataset not found. "
            "Run the data preparation script first."
        )

    except Exception as e:
        st.error(f"Forecasting module error: {e}")



# =====================================================
# OTHER MODULES
# =====================================================


elif page == "Customer Insights":

    st.markdown("## Customer Insights")
    st.caption(
        "Understand customer behavior, loyalty, spending patterns and geographic distribution."
    )

    try:
        # ---------------------------------------------
        # CUSTOMER SUMMARY
        # ---------------------------------------------

        customer_summary = get_data("""
            SELECT
                COUNT(*) AS total_customers,
                COALESCE(SUM(total_orders), 0) AS total_orders,
                COALESCE(SUM(total_spent), 0) AS total_spent,
                COALESCE(AVG(average_order_value), 0) AS avg_order_value,
                COUNT(*) FILTER (WHERE total_orders > 1) AS repeat_customers,
                COUNT(*) FILTER (WHERE total_orders = 1) AS one_time_customers
            FROM dbt_dev.fct_customer_behavior
        """)

        total_customers = int(customer_summary.iloc[0]["total_customers"])
        total_orders = int(customer_summary.iloc[0]["total_orders"])
        total_spent = float(customer_summary.iloc[0]["total_spent"])
        avg_order_value = float(customer_summary.iloc[0]["avg_order_value"])
        repeat_customers = int(customer_summary.iloc[0]["repeat_customers"])
        one_time_customers = int(customer_summary.iloc[0]["one_time_customers"])

        repeat_rate = (
            repeat_customers / total_customers * 100
            if total_customers else 0
        )

        # ---------------------------------------------
        # KPI CARDS
        # ---------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "TOTAL CUSTOMERS",
            f"{total_customers:,}"
        )

        c2.metric(
            " REPEAT CUSTOMERS",
            f"{repeat_customers:,}"
        )

        c3.metric(
            "TOTAL CUSTOMER SPEND",
            f"R${total_spent:,.2f}"
        )

        c4.metric(
            " REPEAT CUSTOMER RATE",
            f"{repeat_rate:.2f}%"
        )

        st.divider()

        # ---------------------------------------------
        # CUSTOMER TYPE DISTRIBUTION
        # ---------------------------------------------

        customer_types = get_data("""
            SELECT
                customer_type,
                COUNT(*) AS total_customers,
                SUM(total_spent) AS total_spent
            FROM dbt_dev.fct_customer_behavior
            GROUP BY customer_type
            ORDER BY total_customers DESC
        """)

        left, right = st.columns([1.3, 1])

        with left:
            st.markdown(
                '<div class="section-heading">Customer Segmentation</div>',
                unsafe_allow_html=True
            )

            if not customer_types.empty:
                fig = px.pie(
                    customer_types,
                    names="customer_type",
                    values="total_customers",
                    hole=0.68,
                    color_discrete_sequence=[
                        "#38D9F5",
                        "#648BFF",
                        "#A78BFA",
                        "#34D399"
                    ]
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    marker=dict(
                        line=dict(color="#0B1120", width=3)
                    )
                )

                fig = style_chart(fig, 350)
                st.plotly_chart(fig, width="stretch")

        with right:
            st.markdown(
                '<div class="section-heading">Customer Spending</div>',
                unsafe_allow_html=True
            )

            if not customer_types.empty:
                fig = px.bar(
                    customer_types,
                    x="customer_type",
                    y="total_spent",
                    color="customer_type",
                    labels={
                        "customer_type": "Customer Type",
                        "total_spent": "Total Spending (R$)"
                    },
                    color_discrete_sequence=[
                        "#38D9F5",
                        "#648BFF",
                        "#A78BFA",
                        "#34D399"
                    ]
                )

                fig = style_chart(fig, 350)
                st.plotly_chart(fig, width="stretch")

        st.divider()

        # ---------------------------------------------
        # GEOGRAPHIC CUSTOMER ANALYSIS
        # ---------------------------------------------

        geographic_data = get_data("""
            SELECT
                customer_state,
                COUNT(*) AS total_customers,
                SUM(total_spent) AS total_spent
            FROM dbt_dev.int_customer_metrics
            GROUP BY customer_state
            ORDER BY total_customers DESC
            LIMIT 10
        """)

        city_data = get_data("""
            SELECT
                customer_city,
                COUNT(*) AS total_customers,
                SUM(total_spent) AS total_spent
            FROM dbt_dev.int_customer_metrics
            GROUP BY customer_city
            ORDER BY total_customers DESC
            LIMIT 10
        """)

        left, right = st.columns(2)

        with left:
            st.markdown(
                '<div class="section-heading">Top Customer States</div>',
                unsafe_allow_html=True
            )

            fig = px.bar(
                geographic_data.sort_values("total_customers"),
                x="total_customers",
                y="customer_state",
                orientation="h",
                labels={
                    "customer_state": "State",
                    "total_customers": "Customers"
                },
                color="total_customers",
                color_continuous_scale=["#1D4ED8", "#38D9F5"]
            )

            fig = style_chart(fig, 380)
            st.plotly_chart(fig, width="stretch")

        with right:
            st.markdown(
                '<div class="section-heading">Top Customer Cities</div>',
                unsafe_allow_html=True
            )

            fig = px.bar(
                city_data.sort_values("total_customers"),
                x="total_customers",
                y="customer_city",
                orientation="h",
                labels={
                    "customer_city": "City",
                    "total_customers": "Customers"
                },
                color="total_customers",
                color_continuous_scale=["#4338CA", "#A78BFA"]
            )

            fig = style_chart(fig, 380)
            st.plotly_chart(fig, width="stretch")

        st.divider()

        # ---------------------------------------------
        # CUSTOMER PERFORMANCE TABLE
        # ---------------------------------------------

        st.markdown(
            '<div class="section-heading">Customer Performance Details</div>',
            unsafe_allow_html=True
        )

        customer_details = get_data("""
            SELECT
                customer_unique_id,
                customer_type,
                total_orders,
                total_spent,
                average_order_value,
                first_purchase_date,
                last_purchase_date,
                avg_days_between_orders
            FROM dbt_dev.fct_customer_behavior
            ORDER BY total_spent DESC
            LIMIT 100
        """)

        st.dataframe(
            customer_details,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Showing the top 100 customers ranked by total spending."
        )
        
        # ---------------------------------------------
        # CUSTOMER LIFETIME VALUE ANALYSIS
        # ---------------------------------------------

        st.divider()

        st.markdown(
            '<div class="section-heading">Customer Lifetime Value Analysis</div>',
            unsafe_allow_html=True
        )

        clv_data = get_data("""
            SELECT
                customer_unique_id,
                total_orders,
                total_spent,
                average_order_value,
                customer_type
            FROM dbt_dev.fct_customer_behavior
            WHERE total_spent IS NOT NULL
            ORDER BY total_spent DESC
        """)

        if not clv_data.empty:

            # Historical customer value segmentation
            clv_data["value_segment"] = pd.qcut(
                clv_data["total_spent"].rank(method="first"),
                q=[0, 0.50, 0.80, 1.0],
                labels=["Low Value", "Medium Value", "High Value"]
            )

            total_clv_revenue = clv_data["total_spent"].sum()
            avg_clv = clv_data["total_spent"].mean()
            median_clv = clv_data["total_spent"].median()

            # CLV KPI cards
            c1, c2, c3 = st.columns(3)

            c1.metric(
                "AVERAGE HISTORICAL CLV",
                f"R${avg_clv:,.2f}"
            )

            c2.metric(
                "MEDIAN CUSTOMER VALUE",
                f"R${median_clv:,.2f}"
            )

            c3.metric(
                "CUSTOMER REVENUE",
                f"R${total_clv_revenue:,.2f}"
            )

            st.divider()

            # Customer segment summary
            segment_summary = (
                clv_data.groupby("value_segment", observed=False)
                .agg(
                    customers=("customer_unique_id", "count"),
                    revenue=("total_spent", "sum")
                )
                .reset_index()
            )

            segment_summary["revenue_contribution"] = (
                segment_summary["revenue"] /
                total_clv_revenue * 100
            )

            left, right = st.columns(2)

            with left:
                st.markdown(
                    '<div class="section-heading">Customer Value Distribution</div>',
                    unsafe_allow_html=True
                )

                fig = px.pie(
                    segment_summary,
                    names="value_segment",
                    values="customers",
                    hole=0.65,
                    color_discrete_sequence=[
                        "#38D9F5",
                        "#648BFF",
                        "#A78BFA"
                    ]
                )

                fig = style_chart(fig, 350)
                st.plotly_chart(fig, width="stretch")

            with right:
                st.markdown(
                    '<div class="section-heading">Revenue Contribution</div>',
                    unsafe_allow_html=True
                )

                fig = px.bar(
                    segment_summary,
                    x="value_segment",
                    y="revenue_contribution",
                    color="value_segment",
                    text_auto=".1f",
                    labels={
                        "value_segment": "Customer Segment",
                        "revenue_contribution": "Revenue Contribution (%)"
                    },
                    color_discrete_sequence=[
                        "#38D9F5",
                        "#648BFF",
                        "#A78BFA"
                    ]
                )

                fig = style_chart(fig, 350)
                st.plotly_chart(fig, width="stretch")

            st.divider()

            # Top 10 valuable customers
            st.markdown(
                '<div class="section-heading">Top 10 Most Valuable Customers</div>',
                unsafe_allow_html=True
            )

            top_clv_customers = clv_data.head(10)

            st.dataframe(
                top_clv_customers[
                    [
                        "customer_unique_id",
                        "total_orders",
                        "total_spent",
                        "average_order_value",
                        "value_segment"
                    ]
                ],
                width="stretch",
                hide_index=True
            )

            # Customer spending distribution
            st.markdown(
                '<div class="section-heading">Historical Customer Spending Distribution</div>',
                unsafe_allow_html=True
            )

            fig = px.histogram(
                clv_data,
                x="total_spent",
                nbins=40,
                labels={
                    "total_spent": "Historical Customer Spending"
                }
            )

            fig = style_chart(fig, 380)
            st.plotly_chart(fig, width="stretch")

            st.caption(
                "Historical CLV represents cumulative customer spending "
                "in the available dataset, not predicted future revenue. "
                "Segments are based on customer spending percentiles."
            )

        else:
            st.info("No customer data available for CLV analysis.")


        # ---------------------------------------------
        # CUSTOMER COHORT RETENTION ANALYSIS
        # ---------------------------------------------
        st.divider()
        st.subheader("Customer Cohort Retention Analysis")

        cohort_query = """
        WITH customer_orders AS (
            SELECT DISTINCT
                customer_unique_id,
                order_id,
                DATE_TRUNC('month', order_purchase_timestamp)::date AS order_month
            FROM dbt_dev.int_orders_enriched
            WHERE order_status = 'delivered'
              AND customer_unique_id IS NOT NULL
              AND order_purchase_timestamp IS NOT NULL
        ),

        customer_cohorts AS (
            SELECT
                customer_unique_id,
                MIN(order_month) AS cohort_month
            FROM customer_orders
            GROUP BY customer_unique_id
        ),

        cohort_sizes AS (
            SELECT
                cohort_month,
                COUNT(*) AS cohort_size
            FROM customer_cohorts
            GROUP BY cohort_month
        ),

        cohort_activity AS (
            SELECT DISTINCT
                o.customer_unique_id,
                c.cohort_month,
                o.order_month,
                (
                    EXTRACT(YEAR FROM AGE(o.order_month, c.cohort_month)) * 12
                    + EXTRACT(MONTH FROM AGE(o.order_month, c.cohort_month))
                )::integer AS cohort_index
            FROM customer_orders o
            JOIN customer_cohorts c
              ON o.customer_unique_id = c.customer_unique_id
        ),

        max_month AS (
            SELECT MAX(order_month) AS latest_month
            FROM customer_orders
        ),

        cohort_periods AS (
            SELECT
                cm.cohort_month,
                gs.cohort_index
            FROM (
                SELECT DISTINCT cohort_month
                FROM customer_cohorts
            ) cm
            CROSS JOIN max_month m
            CROSS JOIN LATERAL generate_series(
                0,
                (
                    EXTRACT(YEAR FROM AGE(m.latest_month, cm.cohort_month)) * 12
                    + EXTRACT(MONTH FROM AGE(m.latest_month, cm.cohort_month))
                )::integer
            ) AS gs(cohort_index)
        )

        SELECT
            p.cohort_month,
            p.cohort_index,
            s.cohort_size,
            COUNT(DISTINCT a.customer_unique_id) AS active_customers,
            ROUND(
                COUNT(DISTINCT a.customer_unique_id)::numeric
                / NULLIF(s.cohort_size, 0) * 100,
                2
            ) AS retention_rate
        FROM cohort_periods p
        JOIN cohort_sizes s
          ON p.cohort_month = s.cohort_month
        LEFT JOIN cohort_activity a
          ON a.cohort_month = p.cohort_month
         AND a.cohort_index = p.cohort_index
        GROUP BY
            p.cohort_month,
            p.cohort_index,
            s.cohort_size
        ORDER BY
            p.cohort_month,
            p.cohort_index;
        """

        cohort_data = get_data(cohort_query)

        if not cohort_data.empty:
            cohort_data["cohort_month"] = pd.to_datetime(
                cohort_data["cohort_month"]
            )

            # Cohort retention matrix
            retention_matrix = cohort_data.pivot(
                index="cohort_month",
                columns="cohort_index",
                values="retention_rate"
            )

            retention_matrix.index = retention_matrix.index.strftime("%Y-%m")
            retention_matrix = retention_matrix.astype(float)

            st.caption(
                "Each row represents customers acquired in a particular month. "
                "Columns show their retention in subsequent months. "
                "Only delivered orders are included."
            )

            cohort_metric = st.selectbox(
                "Select Cohort Metric",
                ["Retention Rate (%)", "Active Customers"],
                key="cohort_metric"
            )

            if cohort_metric == "Retention Rate (%)":
                heatmap_data = retention_matrix
                color_label = "Retention (%)"
                chart_title = "Monthly Customer Retention Heatmap"
                text_format = ".1f"
            else:
                heatmap_data = cohort_data.pivot(
                    index="cohort_month",
                    columns="cohort_index",
                    values="active_customers"
                )
                heatmap_data.index = heatmap_data.index.strftime("%Y-%m")
                color_label = "Active Customers"
                chart_title = "Monthly Active Customer Cohorts"
                text_format = "d"

            fig = px.imshow(
                heatmap_data,
                text_auto=text_format,
                aspect="auto",
                color_continuous_scale="Blues",
                labels={
                    "x": "Months Since First Purchase",
                    "y": "Cohort Month",
                    "color": color_label
                },
                title=chart_title
            )

            fig.update_layout(height=550)
            fig = style_chart(fig, 550)
            st.plotly_chart(fig, width="stretch")

            st.caption(
                "A 0% retention value means no customers from that cohort "
                "made a delivered purchase in that observed month."
            )
        else:
            st.info("No cohort retention data available.")

        # ---------------------------------------------
        # CUSTOMER CHURN & RETENTION ANALYSIS
        # ---------------------------------------------
        st.divider()
        st.subheader("Customer Churn & Retention Analysis")

        st.caption(
            "Analyze inactivity patterns among recently active "
            "repeat customers using the historical observation window."
        )

        churn_file = "reports/analysis/customer_churn_cohort.csv"

        if os.path.exists(churn_file):
            churn_df = pd.read_csv(churn_file)

            required_churn_columns = [
                "customer_unique_id",
                "total_orders",
                "total_spent",
                "average_order_value",
                "recency_days",
                "customer_tenure_days",
                "future_orders",
                "churn"
            ]

            missing_columns = [
                col for col in required_churn_columns
                if col not in churn_df.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing churn columns: {missing_columns}"
                )
            else:
                churn_df["churn"] = pd.to_numeric(
                    churn_df["churn"], errors="coerce"
                )

                churn_df = churn_df.dropna(
                    subset=["churn"]
                )

                churn_df["churn"] = churn_df["churn"].astype(int)

                churn_df = churn_df[
                    churn_df["churn"].isin([0, 1])
                ].copy()

                total_churn_customers = len(churn_df)

                inactive_count = int(
                    (churn_df["churn"] == 1).sum()
                )

                retained_count = int(
                    (churn_df["churn"] == 0).sum()
                )

                inactivity_rate = (
                    inactive_count / total_churn_customers * 100
                    if total_churn_customers else 0
                )

                retention_rate = (
                    retained_count / total_churn_customers * 100
                    if total_churn_customers else 0
                )

                # KPI CARDS
                k1, k2, k3, k4 = st.columns(4)

                k1.metric(
                    "ANALYZED CUSTOMERS",
                    f"{total_churn_customers:,}"
                )

                k2.metric(
                    "INACTIVE CUSTOMERS",
                    f"{inactive_count:,}"
                )

                k3.metric(
                    "OBSERVED INACTIVITY RATE",
                    f"{inactivity_rate:.2f}%"
                )

                k4.metric(
                    "OBSERVED RETENTION RATE",
                    f"{retention_rate:.2f}%"
                )

                st.info(
                    "Scope: This analysis covers recently active repeat "
                    "customers only. Inactivity is based on the historical "
                    "observation window and does not confirm permanent churn."
                )

                st.divider()

                # INACTIVITY DISTRIBUTION
                col1, col2 = st.columns(2)

                with col1:
                    churn_distribution = pd.DataFrame({
                        "Customer Status": [
                            "Retained", "Inactive"
                        ],
                        "Customers": [
                            retained_count, inactive_count
                        ]
                    })

                    fig = px.pie(
                        churn_distribution,
                        names="Customer Status",
                        values="Customers",
                        hole=0.55,
                        title="Customer Inactivity Distribution"
                    )

                    fig.update_traces(
                        textinfo="percent+label"
                    )

                    fig = style_chart(fig, 400)
                    st.plotly_chart(
                        fig, 
                        width="stretch",
                        key="churn_distribution_chart"
                    )

                with col2:
                    spending_comparison = (
                        churn_df.groupby("churn")["total_spent"]
                        .mean()
                        .reset_index()
                    )

                    spending_comparison["Customer Status"] = (
                        spending_comparison["churn"].map({
                            0: "Retained",
                            1: "Inactive"
                        })
                    )

                    fig = px.bar(
                        spending_comparison,
                        x="Customer Status",
                        y="total_spent",
                        color="Customer Status",
                        text_auto=".2f",
                        title="Average Customer Spending by Status",
                        labels={
                            "total_spent": "Average Spending (R$)",
                            "Customer Status": "Customer Status"
                        }
                    )

                    fig = style_chart(fig, 400)
                    st.plotly_chart(
                        fig, width="stretch", key="churn_spending_chart"
                    )

                
                # RECENCY DISTRIBUTION
                churn_df["customer_status"] = churn_df["churn"].map({
                    0: "Retained",
                    1: "Inactive"
                })

                fig = px.histogram(
                    churn_df,
                    x="recency_days",
                    color="customer_status",
                    nbins=25,
                    barmode="overlay",
                    opacity=0.7,
                    title="Customer Recency Distribution",
                    labels={
                        "recency_days": "Days Since Last Purchase",
                        "customer_status": "Customer Status"
                    },
                    category_orders={
                        "customer_status": ["Retained", "Inactive"]
                    }
                )

                fig = style_chart(fig, 400)
                st.plotly_chart(
                    fig, 
                    width="stretch",
                    key="churn_recency_chart"
                )


                # CUSTOMER DETAILS
                st.subheader("Customer Churn Details")

                status_filter = st.selectbox(
                    "Select Customer Status",
                    ["All", "Retained", "Inactive"],
                    key="churn_status_filter"
                )

                filtered_churn = churn_df.copy()

                if status_filter == "Retained":
                    filtered_churn = filtered_churn[
                        filtered_churn["churn"] == 0
                    ]
                elif status_filter == "Inactive":
                    filtered_churn = filtered_churn[
                        filtered_churn["churn"] == 1
                    ]

                display_columns = [
                    "customer_unique_id",
                    "total_orders",
                    "total_spent",
                    "recency_days",
                    "customer_tenure_days",
                    "churn"
                ]

                display_df = filtered_churn[
                    display_columns
                ].copy()

                display_df["customer_unique_id"] = (
                    display_df["customer_unique_id"]
                    .astype(str)
                    .str[:8] + "..."
                )

                display_df["Customer Status"] = (
                    display_df["churn"].map({
                        0: "Retained",
                        1: "Inactive"
                    })
                )

                display_df = display_df.drop(
                    columns=["churn"]
                )

                display_df = display_df.sort_values(
                    "recency_days",
                    ascending=False
                )

                st.dataframe(
                    display_df.head(100),
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    "Showing up to 100 customers. Customer IDs are "
                    "masked to protect customer privacy."
                )

        else:
            st.warning(
                "Customer churn analysis file not found."
            )

        # ---------------------------------------------
        # CUSTOMER SEGMENTATION & RFM ANALYSIS
        # ---------------------------------------------
        st.divider()
        st.subheader("Customer Segmentation & RFM Analysis")
        st.caption(
            "Understand customer value, purchasing frequency "
            "and engagement using RFM segmentation."
        )

        rfm_df = pd.read_csv(
            "reports/analysis/customer_segmentation.csv"
        )

        required_columns = [
            "customer_unique_id", "recency", "frequency",
            "monetary", "R_score", "F_score", "M_score",
            "RFM_score", "customer_segment"
        ]

        if not all(col in rfm_df.columns for col in required_columns):
            st.error("RFM dataset is missing required columns.")
        else:
            segment_summary = rfm_df.groupby("customer_segment").agg(
                customer_count=("customer_unique_id", "nunique"),
                total_revenue=("monetary", "sum"),
                avg_recency=("recency", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_monetary=("monetary", "mean")
            ).reset_index()

            total_customers = rfm_df["customer_unique_id"].nunique()
            total_revenue = rfm_df["monetary"].sum()

            high_value_segments = [
                "Champions", "Loyal Customers", "Potential Loyalists"
            ]
            risk_segments = ["At Risk", "Lost Customers"]

            high_value_count = rfm_df[
                rfm_df["customer_segment"].isin(high_value_segments)
            ]["customer_unique_id"].nunique()

            risk_count = rfm_df[
                rfm_df["customer_segment"].isin(risk_segments)
            ]["customer_unique_id"].nunique()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Analyzed Customers", f"{total_customers:,}")
            col2.metric("Customer Segments", f"{len(segment_summary)}")
            col3.metric("High-Value Customers", f"{high_value_count:,}")
            col4.metric("At-Risk & Lost Customers", f"{risk_count:,}")

            st.caption(
                f"RFM customer revenue: R${total_revenue:,.2f} | "
                f"At-risk/lost share: "
                f"{risk_count / total_customers * 100:.1f}%"
            )

            st.markdown("### Customer Segment Distribution")

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig = px.pie(
                    segment_summary,
                    names="customer_segment",
                    values="customer_count",
                    hole=0.55,
                    title="Customer Distribution by Segment"
                )
                fig = style_chart(fig, 400)
                st.plotly_chart(fig, width="stretch")

            with chart_col2:
                revenue_summary = segment_summary.sort_values(
                    "total_revenue", ascending=False
                )

                fig = px.bar(
                    revenue_summary,
                    x="customer_segment",
                    y="total_revenue",
                    color="customer_segment",
                    title="Revenue Contribution by Segment",
                    labels={
                        "customer_segment": "Customer Segment",
                        "total_revenue": "Revenue (R$)"
                    },
                    text_auto=".2s"
                )
                fig.update_layout(showlegend=False, xaxis_tickangle=-25)
                fig = style_chart(fig, 400)
                st.plotly_chart(fig, width="stretch")

            st.markdown("### RFM Score Analysis")

            score_summary = rfm_df.groupby("customer_segment").agg(
                R=("R_score", "mean"),
                F=("F_score", "mean"),
                M=("M_score", "mean")
            )

            fig = px.imshow(
                score_summary,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Blues",
                labels={
                    "x": "RFM Dimension",
                    "y": "Customer Segment",
                    "color": "Average Score"
                },
                title="Average Recency, Frequency & Monetary Scores"
            )
            fig = style_chart(fig, 350)
            st.plotly_chart(fig, width="stretch")

            st.markdown("### Explore Individual Customer Segments")

            selected_segment = st.selectbox(
                "Select Customer Segment",
                sorted(rfm_df["customer_segment"].unique())
            )

            filtered_customers = rfm_df[
                rfm_df["customer_segment"] == selected_segment
            ].sort_values("monetary", ascending=False)

            st.write(
                f"**{selected_segment}:** "
                f"{len(filtered_customers):,} customers"
            )

            display_columns = [
                "customer_unique_id", "recency", "frequency",
                "monetary", "R_score", "F_score", "M_score", "RFM_score"
            ]

            st.dataframe(
                filtered_customers[display_columns].head(100),
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Showing up to 100 customers, sorted by monetary value. "
                "RFM scores are based on the existing segmentation model."
            )

    except Exception as e:
        st.error(f"Unable to load customer insights: {e}")



elif page == "Product Performance":
    st.markdown("## Product Performance")
    st.caption("Analyze product sales, category performance and best-selling products.")

    try:
        products = get_data("""
            SELECT
                product_id,
                COALESCE(product_category_name, 'Unknown') AS category,
                total_units_sold,
                total_sales_value,
                average_selling_price,
                total_freight_value
            FROM dbt_dev.dim_products
        """)

        if products.empty:
            st.warning("No product data available.")
        else:
            # KPI calculations
            total_products = products["product_id"].nunique()
            total_units = products["total_units_sold"].fillna(0).sum()
            total_revenue = products["total_sales_value"].fillna(0).sum()
            avg_price = products["average_selling_price"].fillna(0).mean()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("TOTAL PRODUCTS", f"{total_products:,}")
            c2.metric(" UNITS SOLD", f"{int(total_units):,}")
            c3.metric(" PRODUCT REVENUE", f"R${total_revenue:,.2f}")
            c4.metric(" AVG. SELLING PRICE", f"R${avg_price:,.2f}")

            st.divider()

            # Category performance
            category_data = get_data("""
                SELECT
                    COALESCE(product_category_name, 'Unknown') AS category,
                    COUNT(DISTINCT product_id) AS total_products,
                    SUM(total_units_sold) AS units_sold,
                    SUM(total_sales_value) AS revenue
                FROM dbt_dev.dim_products
                GROUP BY 1
                ORDER BY revenue DESC
            """)

            # Best-selling products
            top_products = products.sort_values(
                "total_units_sold", ascending=False
            ).head(10)

            left, right = st.columns([1.5, 1])

            with left:
                st.markdown(
                    '<div class="section-heading">Category Revenue Performance</div>',
                    unsafe_allow_html=True
                )

                if not category_data.empty:
                    fig = px.bar(
                        category_data.head(12).sort_values("revenue"),
                        x="revenue",
                        y="category",
                        orientation="h",
                        labels={
                            "revenue": "Revenue (R$)",
                            "category": "Product Category"
                        },
                        color="revenue",
                        color_continuous_scale=["#2563EB", "#38D9F5"]
                    )
                    fig = style_chart(fig, 430)
                    fig.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No category data available.")

            with right:
                st.markdown(
                    '<div class="section-heading">Category Distribution</div>',
                    unsafe_allow_html=True
                )

                if not category_data.empty:
                    fig = px.pie(
                        category_data.head(8),
                        names="category",
                        values="revenue",
                        hole=0.68
                    )
                    fig.update_traces(
                        textposition="inside",
                        textinfo="percent",
                        marker=dict(
                            line=dict(color="#0B1120", width=3)
                        )
                    )
                    fig = style_chart(fig, 430)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No category data available.")

            st.divider()

            # Top selling products
            st.markdown(
                '<div class="section-heading">Top 10 Best-Selling Products</div>',
                unsafe_allow_html=True
            )

            if not top_products.empty:
                fig = px.bar(
                    top_products.sort_values("total_units_sold"),
                    x="total_units_sold",
                    y="product_id",
                    orientation="h",
                    color="total_units_sold",
                    labels={
                        "total_units_sold": "Units Sold",
                        "product_id": "Product ID"
                    },
                    color_continuous_scale=["#2563EB", "#38D9F5"]
                )
                fig = style_chart(fig, 450)
                fig.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")

            st.divider()

            # Category details
            st.markdown(
                '<div class="section-heading">Category Performance Details</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                category_data,
                width="stretch",
                hide_index=True
            )

            # Product details
            st.markdown(
                '<div class="section-heading">Product Performance Details</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                products.sort_values(
                    "total_sales_value", ascending=False
                ),
                width="stretch",
                hide_index=True
            )

    except Exception as e:
        st.error(f"Unable to load product performance: {e}")



elif page == "Delivery Performance":
    st.markdown("## Delivery Performance")
    st.caption(
        "Monitor delivery efficiency, late shipments and customer fulfillment performance."
    )

    try:
        # -------------------------------------------------
        # DELIVERY KPI SUMMARY
        # -------------------------------------------------

        summary = get_data("""
            SELECT
                COUNT(*) FILTER (
                    WHERE order_status = 'delivered'
                ) AS total_delivered,

                COUNT(*) FILTER (
                    WHERE order_status = 'delivered'
                    AND delivery_status IN ('Early', 'On Time')
                ) AS successful_deliveries,

                COUNT(*) FILTER (
                    WHERE order_status = 'delivered'
                    AND delivery_status = 'Late'
                ) AS late_orders,

                COUNT(*) FILTER (
                    WHERE order_status <> 'delivered'
                ) AS not_delivered,

                COALESCE(
                    ROUND(
                        AVG(actual_delivery_days) FILTER (
                            WHERE order_status = 'delivered'
                            AND actual_delivery_days IS NOT NULL
                        ), 2
                    ), 0
                ) AS avg_delivery_days,

                COALESCE(
                    ROUND(
                        AVG(delivery_delay_days) FILTER (
                            WHERE order_status = 'delivered'
                            AND delivery_status = 'Late'
                        ), 2
                    ), 0
                ) AS avg_late_delay

            FROM dbt_dev.fct_delivery_performance
        """)

        total_delivered = int(summary.iloc[0]["total_delivered"])
        successful = int(summary.iloc[0]["successful_deliveries"])
        late_orders = int(summary.iloc[0]["late_orders"])
        not_delivered = int(summary.iloc[0]["not_delivered"])

        avg_delivery_days = float(summary.iloc[0]["avg_delivery_days"])
        avg_late_delay = float(summary.iloc[0]["avg_late_delay"])

        delivery_rate = (
            successful / total_delivered * 100
            if total_delivered > 0 else 0
        )

        # -------------------------------------------------
        # KPI CARDS
        # -------------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            " DELIVERED ORDERS",
            f"{total_delivered:,}"
        )

        c2.metric(
            " ON-TIME PERFORMANCE",
            f"{delivery_rate:.2f}%"
        )

        c3.metric(
            " LATE DELIVERIES",
            f"{late_orders:,}"
        )

        c4.metric(
            " AVG. DELIVERY TIME",
            f"{avg_delivery_days:.2f} days"
        )

        st.caption(
            f"Additional insight: {not_delivered:,} orders not delivered  "
            f"Late orders average {avg_late_delay:.2f} days beyond estimate."
        )

        st.divider()

        # -------------------------------------------------
        # DELIVERY OUTCOME DISTRIBUTION
        # -------------------------------------------------

        outcomes = get_data("""
            SELECT
                CASE
                    WHEN order_status = 'delivered'
                    THEN COALESCE(delivery_status, 'Unknown')
                    ELSE 'Not Delivered'
                END AS delivery_outcome,

                COUNT(DISTINCT order_id) AS total_orders

            FROM dbt_dev.fct_delivery_performance
            GROUP BY 1
            ORDER BY total_orders DESC
        """)

        # -------------------------------------------------
        # MONTHLY DELIVERY TREND
        # -------------------------------------------------

        monthly_delivery = get_data("""
            SELECT
                DATE_TRUNC('month', order_purchase_timestamp) AS month,
                delivery_status,
                COUNT(DISTINCT order_id) AS total_orders

            FROM dbt_dev.fct_delivery_performance

            WHERE order_status = 'delivered'
              AND order_purchase_timestamp IS NOT NULL

            GROUP BY 1, 2
            ORDER BY 1
        """)

        left, right = st.columns([1.5, 1])

        with left:
            st.markdown(
                '<div class="section-heading">Monthly Delivery Performance</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="panel-note">Monthly delivered orders by delivery outcome</div>',
                unsafe_allow_html=True
            )

            if not monthly_delivery.empty:
                fig = px.bar(
                    monthly_delivery,
                    x="month",
                    y="total_orders",
                    color="delivery_status",
                    barmode="stack",
                    labels={
                        "month": "Month",
                        "total_orders": "Orders",
                        "delivery_status": "Delivery Status"
                    },
                    color_discrete_map={
                        "Early": "#38D9F5",
                        "On Time": "#34D399",
                        "Late": "#F87171"
                    }
                )

                fig = style_chart(fig, 400)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No monthly delivery data available.")

        with right:
            st.markdown(
                '<div class="section-heading">Delivery Outcome Distribution</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="panel-note">Overall delivery status breakdown</div>',
                unsafe_allow_html=True
            )

            if not outcomes.empty:
                fig = px.pie(
                    outcomes,
                    names="delivery_outcome",
                    values="total_orders",
                    hole=0.68,
                    color="delivery_outcome",
                    color_discrete_map={
                        "Early": "#38D9F5",
                        "On Time": "#34D399",
                        "Late": "#F87171",
                        "Not Delivered": "#A78BFA"
                    }
                )

                fig.update_traces(
                    textposition="inside",
                    textinfo="percent",
                    marker=dict(
                        line=dict(color="#0B1120", width=3)
                    )
                )

                fig = style_chart(fig, 400)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No delivery outcome data available.")

        st.divider()

        # -------------------------------------------------
        # DELIVERY STATUS SUMMARY
        # -------------------------------------------------

        st.markdown(
            '<div class="section-heading">Delivery Status Summary</div>',
            unsafe_allow_html=True
        )

        status_summary = get_data("""
            SELECT
                delivery_status,
                COUNT(DISTINCT order_id) AS total_orders,
                ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
                ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days

            FROM dbt_dev.fct_delivery_performance

            WHERE order_status = 'delivered'

            GROUP BY delivery_status
            ORDER BY total_orders DESC
        """)

        st.dataframe(
            status_summary,
            width="stretch",
            hide_index=True
        )

        st.divider()

        # -------------------------------------------------
        # DELIVERY PERFORMANCE DETAILS
        # -------------------------------------------------

        st.markdown(
            '<div class="section-heading">Delivery Performance Details</div>',
            unsafe_allow_html=True
        )

        delivery_details = get_data("""
            SELECT
                order_id,
                order_status,
                delivery_status,
                actual_delivery_days,
                delivery_delay_days,
                order_purchase_timestamp,
                order_delivered_customer_date,
                order_estimated_delivery_date

            FROM dbt_dev.fct_delivery_performance

            ORDER BY order_purchase_timestamp DESC
            LIMIT 100
        """)

        st.dataframe(
            delivery_details,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Showing the latest 100 delivery records. "
            "Early and On Time deliveries are counted as successful deliveries."
        )

    except Exception as e:
        st.error(f"Unable to load delivery performance: {e}")




# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        padding: 15px 0;
        color: #647B98;
        font-size: 10px;
        letter-spacing: 1px;
    ">
        MARKETMIND AI | POWERED BY POSTGRESQL, DBT & STREAMLIT
        <br><br>
        INTELLIGENCE THAT DRIVES BETTER DECISIONS
    </div>
    """,
    unsafe_allow_html=True,
)
