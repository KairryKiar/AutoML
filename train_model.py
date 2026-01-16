from pycaret.classification import *
import mlflow
import os
import pandas as pd
from pycaret.datasets import get_data

def train_automl_model():
    """
    Trains a classification model using PyCaret, compares models, 
    and registers the best one in MLflow.
    """
    print("Loading data...")
    data_path = "/opt/airflow/data"
    ref_data_file = os.path.join(data_path, "reference_data.csv")
    ref_target_file = os.path.join(data_path, "reference_target.csv")
    
    if os.path.exists(ref_data_file) and os.path.exists(ref_target_file):
        print(f"Loading custom data from {data_path}...")
        X = pd.read_csv(ref_data_file)
        y = pd.read_csv(ref_target_file)
        data = pd.concat([X, y], axis=1)
        print(f"Loaded custom dataset: {data.shape}")
    else:
        print("Custom data not found. Loading demo 'juice' dataset...")
        data = get_data('juice', verbose=False)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"MLflow Tracking URI set to: {tracking_uri}")
    
    if 'Purchase' not in data.columns:
        print("ALERT: Target column 'Purchase' missing! Generating fake labels for demo...")
        import random
        data['Purchase'] = [random.choice(['CH', 'MM']) for _ in range(len(data))]
    
    print("Setting up PyCaret...")
    s = setup(data, target='Purchase', session_id=123, 
              log_experiment=False, 
              verbose=False)
              
    print("Comparing models...")
    best_model = compare_models(include=['lr'], fold=2)
    print(f"Best model found: {best_model}")

    results_df = pull()
    
    results_df.to_csv("model_comparison.csv")
    print("Saved model_comparison.csv locally.")
    
    best_metrics = results_df.iloc[0].to_dict()
    print(f"Best Model Metrics: {best_metrics}")
    
    final_model = finalize_model(best_model)
    
    save_model(final_model, 'models/best_model_pipeline')
    print("Model saved locally.")
    
    mlflow.set_experiment("auto_ml_experiment")
    
    with mlflow.start_run() as run:
        print(f"Active Run ID: {run.info.run_id}")
        
        mlflow.log_param("best_model", str(best_model))
        
        mlflow.log_artifact("model_comparison.csv")
        
        for metric_name, metric_value in best_metrics.items():
            if metric_name in ['Accuracy', 'AUC', 'Recall', 'Prec.', 'F1', 'Kappa', 'MCC']:
                try:
                    clean_name = metric_name.replace(".", "")
                    val = float(metric_value)
                    mlflow.log_metric(clean_name, val)
                    print(f"Logged metric: {clean_name}={val}")
                except Exception:
                    pass
        
        mlflow.sklearn.log_model(final_model, "model")
        
        model_uri = f"runs:/{run.info.run_id}/model"
        
        try:
            mlflow.register_model(model_uri, "CreditClassificationModel")
            print("Model registered in MLflow Registry as 'CreditClassificationModel'")
            
            client = mlflow.tracking.MlflowClient()
            latest_version = client.get_latest_versions("CreditClassificationModel", stages=["None"])[0].version
            
            client.transition_model_version_stage(
                name="CreditClassificationModel",
                version=latest_version,
                stage="Staging"
            )
            print(f"Model version {latest_version} transitioned to Staging.")
            
        except Exception as e:
            print(f"MLflow Registration Error: {e}")

if __name__ == "__main__":
    if not os.path.exists('models'):
        os.makedirs('models')
        
    train_automl_model()
