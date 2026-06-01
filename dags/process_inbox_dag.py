import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

INBOX_DIR = os.environ.get("MAUI63_INBOX_DIR", "/data/inbox")
DB_URI = os.environ.get("MAUI63_DB_URI")
RF_DETR_CHECKPOINT = os.environ.get("RF_DETR_CHECKPOINT")
CLASSIFIER_CHECKPOINT = os.environ.get("CLASSIFIER_CHECKPOINT")

default_args = {
    "owner": "maui63",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def scan_inbox(**context):
    """Return list of unprocessed folders in INBOX_DIR."""
    inbox = Path(INBOX_DIR)
    if not inbox.exists():
        return []
    folders = [str(p) for p in inbox.iterdir() if p.is_dir()]
    context["ti"].xcom_push(key="inbox_folders", value=folders)
    return folders


def run_classifier(folder_path: str):
    from maui63_data_archiving.pipelines.prelabel import run_prelabel

    run_prelabel(
        source_path=folder_path,
        pipeline="classification",
        output_db=bool(DB_URI),
        db_uri=DB_URI,
        model_path=CLASSIFIER_CHECKPOINT,
    )


def run_detector(folder_path: str):
    from maui63_data_archiving.pipelines.prelabel import run_prelabel

    run_prelabel(
        source_path=folder_path,
        pipeline="detection",
        output_db=bool(DB_URI),
        db_uri=DB_URI,
        model_path=RF_DETR_CHECKPOINT,
    )


def process_inbox_folders(**context):
    folders = context["ti"].xcom_pull(key="inbox_folders", task_ids="scan_inbox") or []
    for folder in folders:
        run_classifier(folder)
        run_detector(folder)


with DAG(
    dag_id="process_inbox",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule="@hourly",
    catchup=False,
    tags=["maui63", "inference"],
) as dag:

    scan = PythonOperator(
        task_id="scan_inbox",
        python_callable=scan_inbox,
    )

    process = PythonOperator(
        task_id="process_folders",
        python_callable=process_inbox_folders,
    )

    scan >> process
