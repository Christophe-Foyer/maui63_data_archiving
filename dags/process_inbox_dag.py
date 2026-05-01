"""
Placeholder DAG for processing new data from inbox.

Intended flow:
1. Watch data/inbox/ (or configurable path) for new folders
2. For each new folder: run pipelines.inference.run_inference()
3. Store results via db.repository.insert_detections_batch()

To enable:
- Install apache-airflow and add this directory to DAGs folder
- Configure AIRFLOW__CORE__DAGS_FOLDER to include this repo's dags/
- Set environment variables for model path, DB URI, etc.

Example task implementation (pseudo-code):

    from airflow import DAG
    from airflow.operators.python import PythonOperator
    from datetime import datetime

    def process_folder(folder_path: str, **kwargs):
        from maui63_data_archiving.pipelines.prelabel import run_prelabel
        run_prelabel(
            source_path=folder_path,
            model_path=os.environ.get("RF_DETR_CHECKPOINT"),
            output_db=True,
            db_uri=os.environ.get("ANNOTATIONS_DB_URI"),
        )

    with DAG("process_inbox", start_date=datetime(2025, 1, 1), schedule="@daily") as dag:
        PythonOperator(
            task_id="scan_inbox",
            python_callable=scan_inbox_and_process,
        )
"""
