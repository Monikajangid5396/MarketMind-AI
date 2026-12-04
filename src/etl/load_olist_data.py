import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text, URL

# Load environment variables
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

# Database configuration
db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME")
)

engine = create_engine(db_url)

# Dataset directory
DATA_DIR = BASE_DIR / "data" / "raw"

# CSV files
csv_files = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv"
]

CHUNK_SIZE = 50000


def create_raw_schema():
    with engine.begin() as connection:
        connection.execute(
            text("CREATE SCHEMA IF NOT EXISTS raw")
        )
    print("Raw schema ready!")


def load_csv_to_postgres(file_name):
    file_path = DATA_DIR / file_name
    table_name = file_path.stem

    if not file_path.exists():
        print(f"File not found: {file_name}")
        return

    print(f"\nLoading: {file_name}")

    total_rows = 0
    first_chunk = True

    try:
        chunks = pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            dtype=str,
            keep_default_na=False
        )

        for chunk in chunks:
            chunk.to_sql(
                name=table_name,
                con=engine,
                schema="raw",
                if_exists="replace" if first_chunk else "append",
                index=False,
                method="multi",
                chunksize=1000
            )

            total_rows += len(chunk)
            first_chunk = False

            print(f"Loaded {total_rows:,} rows...", end="\r")

        print(f"\nSuccessfully loaded {table_name}: {total_rows:,} rows")

    except Exception as error:
        print(f"\nError loading {file_name}: {error}")
        raise


def main():
    print("=" * 55)
    print("MARKETMIND AI - OLIST ETL PIPELINE")
    print("=" * 55)

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        print("PostgreSQL connection successful!")

        create_raw_schema()

        for file_name in csv_files:
            load_csv_to_postgres(file_name)

        print("\nAll CSV files loaded successfully!")

    except Exception as error:
        print(f"\nETL Pipeline failed: {error}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
