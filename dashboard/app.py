
import streamlit as st
import pandas as pd

from db import get_data, test_connection

st.set_page_config(
    page_title="MarketMind AI | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .block-container {
        padding-top: 2rem;
    }
    div[data-testid="stMetric"] {
        background: #1c2333;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #30394b;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🚀 MarketMind AI")
st.sidebar.caption("Business Analytics & Predictive Intelligence")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Sales Analytics",
        "Customer Insights",
        "Product Performance",
        "Delivery Performance"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Data Source: PostgreSQL | dbt")

st.title("📊 MarketMind AI")
st.subheader(page)
st.caption(
    "Intelligent Business Analytics & Predictive Decision Intelligence Platform"
)

try:
    test_connection()
    st.success("Database Connected Successfully")
except Exception:
    st.error("Database connection failed. Check your .env configuration.")
    st.stop()


if page == "Executive Overview":

    st.markdown("### Business Performance Overview")

    try:
        sales = get_data("""
            SELECT
                COUNT(DISTINCT order_id) AS total_orders,
                COALESCE(SUM(total_product_value), 0) AS total_revenue,
                COALESCE(AVG(total_product_value), 0) AS avg_order_value
            FROM dbt_dev.fct_sales
        """)

        customers = get_data("""
            SELECT COUNT(*) AS total_customers
            FROM dbt_dev.dim_customers
        """)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Orders",
            f"{int(sales.iloc[0]['total_orders']):,}"
        )

        c2.metric(
            "Total Revenue",
            f"₹{sales.iloc[0]['total_revenue']:,.2f}"
        )

        c3.metric(
            "Average Order Value",
            f"₹{sales.iloc[0]['avg_order_value']:,.2f}"
        )

        c4.metric(
            "Total Customers",
            f"{int(customers.iloc[0]['total_customers']):,}"
        )

        st.divider()

        # Monthly Revenue Trend
        st.markdown("### 📈 Monthly Revenue Trend")

        monthly_revenue = get_data("""
            SELECT
                DATE_TRUNC('month', order_purchase_timestamp) AS month,
                SUM(total_product_value) AS revenue
            FROM dbt_dev.fct_sales
            WHERE order_purchase_timestamp IS NOT NULL
            GROUP BY 1
            ORDER BY 1
        """)

        monthly_revenue["month"] = pd.to_datetime(
            monthly_revenue["month"]
        )

        st.line_chart(
            monthly_revenue.set_index("month")["revenue"],
            y_label="Revenue",
            x_label="Month"
        )

        st.divider()

        # Order Status Distribution
        st.markdown("### 📦 Order Status Distribution")

        order_status = get_data("""
            SELECT
                order_status,
                COUNT(DISTINCT order_id) AS total_orders
            FROM dbt_dev.fct_sales
            GROUP BY order_status
            ORDER BY total_orders DESC
        """)

        col1, col2 = st.columns(2)

        with col1:
            st.bar_chart(
                order_status.set_index("order_status")["total_orders"],
                y_label="Number of Orders"
            )

        with col2:
            st.dataframe(
                order_status,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error(f"Unable to load dashboard data: {e}")


else:
    st.info(f"{page} section will be developed in upcoming steps.")
