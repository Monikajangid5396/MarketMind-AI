
import streamlit as st
import pandas as pd

from db import get_data, test_connection

# Page configuration
st.set_page_config(
    page_title="MarketMind AI | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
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

# Sidebar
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

# Dashboard heading
st.title("📊 MarketMind AI")
st.subheader(page)
st.caption("Intelligent Business Analytics & Predictive Decision Intelligence Platform")

# Database connection status
try:
    test_connection()
    st.success("Database Connected Successfully")

except Exception as e:
    st.error("Database connection failed. Check your .env configuration.")
    st.stop()

# Executive Overview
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

        c1.metric("Total Orders", f"{int(sales.iloc[0]['total_orders']):,}")
        c2.metric("Total Revenue", f"₹{sales.iloc[0]['total_revenue']:,.2f}")
        c3.metric("Average Order Value", f"₹{sales.iloc[0]['avg_order_value']:,.2f}")
        c4.metric("Total Customers", f"{int(customers.iloc[0]['total_customers']):,}")

        st.divider()
        st.info("Sales, customer, product and delivery analytics are being integrated.")

    except Exception as e:
        st.error(f"Unable to load dashboard data: {e}")

else:
    st.info(f"{page} section will be developed in the next implementation steps.")
