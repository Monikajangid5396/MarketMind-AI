from datetime import datetime, timedelta
import os
import subprocess
import sys
from pathlib import Path

import psycopg2
from airflow.sdk import dag, task


DBT_PROJECT_DIR = "/opt/airflow/marketmind_dbt"
DBT_PROFILES_DIR = "/opt/airflow/dbt_profiles"
APP_ROOT = Path("/opt/airflow")


@dag(
    dag_id="marketmind_ai_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=2),
    },
    tags=["marketmind-ai", "data-pipeline", "dbt", "merchant-risk"],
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
            user=os.environ["DB_USER"],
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
                "--project-dir",
                DBT_PROJECT_DIR,
                "--profiles-dir",
                DBT_PROFILES_DIR,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            raise RuntimeError("dbt run failed!")

        print("dbt run completed successfully!")

    @task
    def test_dbt():
        env = os.environ.copy()
        env["DBT_PROFILES_DIR"] = DBT_PROFILES_DIR

        result = subprocess.run(
            [
                "dbt",
                "test",
                "--project-dir",
                DBT_PROJECT_DIR,
                "--profiles-dir",
                DBT_PROFILES_DIR,
            ],
            env=env,
            capture_output=True,
            text=True,
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        if result.returncode != 0:
            raise RuntimeError("dbt tests failed!")

        print("dbt tests completed successfully!")

    @task
    def run_merchant_intelligence_pipeline():
        if str(APP_ROOT) not in sys.path:
            sys.path.insert(0, str(APP_ROOT))
        from scripts.run_merchant_intelligence import run_pipeline

        summary = run_pipeline()
        print("Merchant pipeline summary:", summary.get("reconciliation"))
        return summary.get("data_quality", [])

    @task
    def validate_data_quality(quality_checks: list):
        failures = [c for c in quality_checks if c.get("status") == "FAIL"]
        if failures:
            raise RuntimeError(f"Data quality checks failed: {failures}")
        print(f"All {len(quality_checks)} data governance checks passed/verified.")

    @task
    def finish_pipeline():
        print("MarketMind AI Pipeline Completed Successfully!")

    start = start_pipeline()
    validate = validate_postgres()
    dbt_run = run_dbt()
    dbt_test = test_dbt()
    merchant_run = run_merchant_intelligence_pipeline()
    dq_check = validate_data_quality(merchant_run)
    finish = finish_pipeline()

    start >> validate >> dbt_run >> dbt_test >> merchant_run >> dq_check >> finish


marketmind_ai_pipeline()
