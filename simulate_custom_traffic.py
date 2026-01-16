import pandas as pd
import requests
import time
import random
import argparse
import sys
import numpy as np

API_URL = "http://localhost:5001/predict"
DATA_PATH = "data/reference_data.csv"

def simulate_traffic(drift_mode=False, n_requests=50):
    print(f"Loading data from {DATA_PATH}...")
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"Numeric columns found: {numeric_cols}")

    print(f"Starting simulation. Drift Mode: {'ON' if drift_mode else 'OFF'}")
    print(f"Sending {n_requests} requests to {API_URL}...")

    success_count = 0
    
    for i in range(n_requests):
        row = df.sample(1).iloc[0].to_dict()
        
        if drift_mode:
            for col in numeric_cols:
                if isinstance(row[col], (int, float)):
                    row[col] = row[col] * 3.0 + 100 

        payload = {"features": row}

        try:
            response = requests.post(API_URL, json=payload)
            if response.status_code == 200:
                print(f"[{i+1}/{n_requests}] Success: {response.json()}")
                success_count += 1
            else:
                print(f"[{i+1}/{n_requests}] Failed: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"[{i+1}/{n_requests}] Connection Error: {e}")
        
        time.sleep(0.1)

    print(f"\nSimulation complete. Successful requests: {success_count}/{n_requests}")
    if drift_mode:
        print("⚠️  Data was drastically altered. Airflow PSI check should now DETECT DRIFT.")
    else:
        print("✅  Data was sent as-is. Airflow PSI check should be NORMAL (No Drift).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate traffic for AutoML API")
    parser.add_argument("--drift", action="store_true", help="Enable data drift (corrupt values) to force retraining")
    parser.add_argument("--count", type=int, default=50, help="Number of requests to send")
    
    args = parser.parse_args()
    simulate_traffic(drift_mode=args.drift, n_requests=args.count)
