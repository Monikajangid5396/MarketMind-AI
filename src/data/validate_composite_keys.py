
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

def load(name):
    return pd.read_csv(DATA_DIR / name)

items = load("olist_order_items_dataset.csv")
payments = load("olist_order_payments_dataset.csv")
reviews = load("olist_order_reviews_dataset.csv")

checks = {
    "Order Items (order_id + order_item_id)": (
        items, ["order_id", "order_item_id"]
    ),
    "Payments (order_id + payment_sequential)": (
        payments, ["order_id", "payment_sequential"]
    ),
    "Reviews (review_id)": (
        reviews, ["review_id"]
    )
}

print("\nCOMPOSITE KEY VALIDATION")
print("=" * 65)

for name, (df, keys) in checks.items():

    duplicates = df.duplicated(subset=keys).sum()

    print(f"\n{name}")
    print("Total Records:", len(df))
    print("Duplicate Key Combinations:", duplicates)

print("\nVALIDATION COMPLETED")









