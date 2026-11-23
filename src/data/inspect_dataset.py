import pandas as pd
from pathlib import Path
DATA_DIR = Path("data/raw")
datasets = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv"
}
for name, filename in datasets.items():
    file_path = DATA_DIR/filename
    df = pd.read_csv(file_path)
    print("\n" + "=" * 70)
    print(f"DATASET: {name.upper()}")
    print("=" * 70)
    print("Shape:",df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nFirst 3 Records:")
    print(df.head(3).to_string(index=False))
    