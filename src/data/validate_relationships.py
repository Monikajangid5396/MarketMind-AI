
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

def load_dataset(filename):
    return pd.read_csv(DATA_DIR / filename)

customers = load_dataset("olist_customers_dataset.csv")
orders = load_dataset("olist_orders_dataset.csv")
items = load_dataset("olist_order_items_dataset.csv")
payments = load_dataset("olist_order_payments_dataset.csv")
reviews = load_dataset("olist_order_reviews_dataset.csv")
products = load_dataset("olist_products_dataset.csv")
sellers = load_dataset("olist_sellers_dataset.csv")
translation = load_dataset("product_category_name_translation.csv")

def check_primary_key(df, column, table):

    total = len(df)
    unique = df[column].nunique()
    duplicates = df[column].duplicated().sum()

    print(f"\n{table}")
    print("Total Records:", total)
    print("Unique Values:", unique)
    print("Duplicate Keys:", duplicates)

def check_foreign_key(child, parent, column, relation):

    child_values = set(child[column].dropna())
    parent_values = set(parent[column].dropna())

    unmatched = child_values - parent_values

    print(f"\n{relation}")
    print("Unmatched Values:", len(unmatched))

print("\nPRIMARY KEY VALIDATION")
print("=" * 60)

check_primary_key(customers, "customer_id", "Customers")
check_primary_key(orders, "order_id", "Orders")
check_primary_key(products, "product_id", "Products")
check_primary_key(sellers, "seller_id", "Sellers")

print("\nFOREIGN KEY VALIDATION")
print("=" * 60)

check_foreign_key(
    orders, customers, "customer_id",
    "Orders -> Customers"
)

check_foreign_key(
    items, orders, "order_id",
    "Order Items -> Orders"
)

check_foreign_key(
    items, products, "product_id",
    "Order Items -> Products"
)

check_foreign_key(
    items, sellers, "seller_id",
    "Order Items -> Sellers"
)

check_foreign_key(
    payments, orders, "order_id",
    "Payments -> Orders"
)

check_foreign_key(
    reviews, orders, "order_id",
    "Reviews -> Orders"
)

print("\nRELATIONSHIP VALIDATION COMPLETED")
