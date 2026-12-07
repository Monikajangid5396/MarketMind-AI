
from datetime import datetime
import os
import subprocess

import psycopg2
from airflow.sdk import dag, task


DBT_PROJECT_DIR = "/opt/airflow/marketmind_dbt"
DBT_PROFILES_DIR = "/opt/airflow/dbt_profiles"


@dag(
    dag_id="marketmind_ai_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    tags=["marketmind-ai", "data-pipeline", "dbt"],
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
            cur.close()
        finally:
            conn.close()

        print("PostgreSQL validation successful!")

    @task
    def run_dbt():
        env = os.environ.copy()
        env["DBT_PROFILES_DIR"] = DBT_PROFILES_DIR

        result = subprocess.run(
            [
                "dbt",
                "run",
                "--project-dir", DBT_PROJECT_DIR,
                "--profiles-dir", DBT_PROFILES_DIR,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            raise Exception("dbt run failed!")

        print("dbt run completed successfully!")

    @task
    def test_dbt():
        env = os.environ.copy()
        env["DBT_PROFILES_DIR"] = DBT_PROFILES_DIR

        result = subprocess.run(
            [
                "dbt",
                "test",
                "--project-dir", DBT_PROJECT_DIR,
                "--profiles-dir", DBT_PROFILES_DIR,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            raise Exception("dbt tests failed!")

        print("dbt tests completed successfully!")

    @task
    def finish_pipeline():
        print("MarketMind AI Pipeline Completed Successfully!")

    start = start_pipeline()
    validate = validate_postgres()
    dbt_run = run_dbt()
    dbt_test = test_dbt()
    finish = finish_pipeline()

    start >> validate >> dbt_run >> dbt_test >> finish


marketmind_ai_pipeline()
