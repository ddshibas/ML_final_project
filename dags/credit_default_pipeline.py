from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

ROOT = Path(__file__).resolve().parents[1]

with DAG('credit_default_pipeline', start_date=datetime(2024, 1, 1), schedule=None, catchup=False, default_args={'retries': 1}, tags=['ml', 'credit-risk']) as dag:
    prepare = BashOperator(task_id='prepare', bash_command='python -m pipeline.prepare', cwd=str(ROOT))
    evaluate = BashOperator(task_id='evaluate', bash_command='python -m pipeline.evaluate', cwd=str(ROOT))
    validate = BashOperator(task_id='validate', bash_command='python -m pipeline.validate', cwd=str(ROOT))
    publish = BashOperator(task_id='publish', bash_command='python -m pipeline.publish', cwd=str(ROOT))
    prepare >> evaluate >> validate >> publish
