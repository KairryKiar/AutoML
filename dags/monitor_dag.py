from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
from airflow.operators.bash import BashOperator
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def branch_drift_check(**kwargs):
    import json
    import pandas as pd
    from pycaret.datasets import get_data
    from drift_detection import check_drift, calculate_psi
    import numpy as np

    print("Starting REAL Drift Check...")
    
    data_path = "/opt/airflow/data/reference_data.csv" 
    
    try:
        if os.path.exists(data_path):
             print(f"Loading custom reference data from {data_path}...")
             ref_df = pd.read_csv(data_path)
        else:
             print("Custom reference data not found. Loading demo 'juice'...")
             ref_df = get_data('juice', verbose=False)
    except Exception as e:
        print(f"Error loading reference data: {e}")
        return 'end_pipeline'

    log_path = '/opt/airflow/logs/requests.jsonl'
    current_data = []
    
    if not os.path.exists(log_path):
        print("No log file found. No drift.")
        return 'end_pipeline'

    with open(log_path, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                if 'inputs' in record:
                    current_data.append(record['inputs'])
                elif 'features' in record:
                    current_data.append(record['features'])
            except:
                pass
    
    # Filter out non-dict items that might crash DataFrame creation
    current_data = [x for x in current_data if isinstance(x, dict)]
    
    if len(current_data) < 10:
        print("Not enough data to check drift (<10 records).")
        return 'end_pipeline'

    curr_df = pd.DataFrame(current_data)
    
    print("Calculating PSI...")
    numeric_cols = ref_df.select_dtypes(include=[np.number]).columns
    curr_numeric_cols = curr_df.select_dtypes(include=[np.number]).columns
    common_cols = [c for c in numeric_cols if c in curr_numeric_cols]
    
    max_psi = 0
    for col in common_cols:
        try:
            curr_values = curr_df[col].dropna().values
            if len(curr_values) == 0:
                continue
                
            psi = calculate_psi(ref_df[col].values, curr_values)
            print(f"PSI for {col}: {psi}")
            if psi > max_psi:
                max_psi = psi
        except Exception as e:
            print(f"Error calculating PSI for {col}: {e}")

    print(f"Max PSI: {max_psi}")
    
    if max_psi > 0.5:
        print(f"DRIFT DETECTED (PSI {max_psi} > 0.5)! Triggering Retraining.")
        return 'retrain_model'
    else:
        print(f"No significant drift (PSI {max_psi} <= 0.5).")
        return 'end_pipeline'

def trigger_retraining(**kwargs):
    print("Drift detected! Triggering retraining pipeline...")
    print("Retraining triggered.")

with DAG(
    'ml_lifecycle_pipeline',
    default_args=default_args,
    description='ML Lifecycle: Validate -> Drift -> Retrain -> Eval -> Promtion',
    schedule_interval=timedelta(days=1),
    start_date=days_ago(1),
    tags=['automl', 'lifecycle'],
) as dag:

    t1_validate = DummyOperator(
        task_id='validate_incoming_data'
    )

    t2_check_drift = BranchPythonOperator(
        task_id='check_data_drift',
        python_callable=branch_drift_check,
    )

    t3_retrain = BashOperator(
        task_id='retrain_model',
        bash_command='python /opt/airflow/train_model.py',
    )

    t4_evaluate = DummyOperator(
        task_id='evaluate_candidate_model'
    )

    t5_register = DummyOperator(
        task_id='register_and_promote_staging'
    )

    t6_end = DummyOperator(
        task_id='end_pipeline',
        trigger_rule='none_failed_or_skipped'
    )

    t1_validate >> t2_check_drift
    
    t2_check_drift >> t3_retrain >> t4_evaluate >> t5_register
    
    t2_check_drift >> t6_end
