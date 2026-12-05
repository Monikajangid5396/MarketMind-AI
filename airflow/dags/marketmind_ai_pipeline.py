
from datetime import datetime
import os

import psycopg2
from airflow.sdk import dag, task


@dag(
    dag_id="marketmind_ai_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["marketmind-ai", "data-pipeline"],
)
def marketmind_ai_pipeline():

    @task
    def start_pipeline():
        print("MarketMind AI Pipeline Started!")

    @task
    def validate_postgres():
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "host.docker.internal"),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "marketmind_ai"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.environ["DB_PASSWORD"],
            connect_timeout=10,
        )

        try:
            cur = conn.cursor()

            cur.execute("SELECT current_database(), current_user")
            print("Database:", cur.fetchone())

            cur.execute("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'dbt_dev'
                ORDER BY table_name
            """)

            tables = cur.fetchall()
            print("dbt_dev tables:")

            for table in tables:
                print("-", table[0])

            if not tables:
                raise Exception("No dbt tables found!")

            cur.close()
        finally:
            conn.close()

        print("PostgreSQL validation successful!")

    @task
    def finish_pipeline():
        print("MarketMind AI Pipeline Completed!")

    start = start_pipeline()
    validate = validate_postgres()
    finish = finish_pipeline()

    start >> validate >> finish


marketmind_ai_pipeline()
