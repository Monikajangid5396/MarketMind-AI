from datetime import datetime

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
    def process_data():
        print("Processing MarketMind AI data...")

    @task
    def finish_pipeline():
        print("MarketMind AI Pipeline Completed!")

    start = start_pipeline()
    process = process_data()
    finish = finish_pipeline()

    start >> process >> finish


marketmind_ai_pipeline()