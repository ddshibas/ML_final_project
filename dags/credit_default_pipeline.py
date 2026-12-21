from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG('credit_default_pipeline', start_date=datetime(2024, 1, 1), schedule=None, catchup=False, default_args={'retries': 1}, tags=['ml', 'credit-risk']) as dag:
    prepare = BashOperator(task_id='prepare', bash_command='python -m pipeline.prepare')
    evaluate = BashOperator(task_id='evaluate', bash_command='python -m pipeline.evaluate')
    validate = BashOperator(task_id='validate', bash_command='python -m pipeline.validate')
    publish = BashOperator(task_id='publish', bash_command='python -m pipeline.publish')
    prepare >> evaluate >> validate >> publish
