from flask import Flask, request, jsonify, render_template
import mlflow
import pandas as pd
import random
import datetime
import os
import json

app = Flask(__name__)

TRAFFIC_SPLIT_THRESHOLD = 0.5 
LOG_FILE = 'logs/requests.jsonl'

mlflow.set_tracking_uri("sqlite:///mlflow.db")

def load_model_from_registry(model_name, stage):
    model_uri = f"models:/{model_name}/{stage}"
    print(f"Loading {model_uri}")
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        return model
    except Exception as e:
        print(f"Error loading {model_uri}: {e}")
        return MockModel()

class MockModel:
    def predict(self, data):
        return [random.choice([0, 1]) for _ in range(len(data))]

print("Initializing models...")
model_a = load_model_from_registry("CreditClassificationModel", "Production")
model_b = load_model_from_registry("CreditClassificationModel", "Staging")

@app.route('/traffic', methods=['POST'])
def set_traffic():
    global TRAFFIC_SPLIT_THRESHOLD
    try:
        data = request.json
        new_split = data.get('split')
        if new_split is not None:
            TRAFFIC_SPLIT_THRESHOLD = float(new_split)
            return jsonify({
                "message": f"Traffic split updated. Staging probability: {TRAFFIC_SPLIT_THRESHOLD}", 
                "current_split": TRAFFIC_SPLIT_THRESHOLD,
                "status": "success"
            })
        return jsonify({"message": "Missing 'split' parameter", "status": "error"}), 400
    except Exception as e:
        return jsonify({"message": str(e), "status": "error"}), 500

def log_request(user_id, model_version, inputs, prediction):
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "user_id": user_id,
        "model_version": model_version,
        "inputs": inputs,
        "prediction": str(prediction[0])
    }
    with open(LOG_FILE, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        user_id = data.get('user_id', 'unknown')
        features = data.get('features', [])
        
        df = pd.DataFrame([features])
        
        if user_id != 'unknown':
             if hash(str(user_id)) % 100 < (TRAFFIC_SPLIT_THRESHOLD * 100):
                 model = model_b
                 version = "Staging"
             else:
                 model = model_a
                 version = "Production"
        else:
            if random.random() < TRAFFIC_SPLIT_THRESHOLD:
                model = model_b
                version = "Staging"
            else:
                model = model_a
                version = "Production"
        
        prediction = model.predict(df)
        log_request(user_id, version, features, prediction)
        
        pred_val = prediction[0]
        if hasattr(pred_val, 'item'): 
            pred_val = pred_val.item() 
        
        return jsonify({
            "model_used": version,
            "prediction": pred_val,
            "status": "success"
        })
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    if not os.path.exists('logs'):
        os.makedirs('logs')
    app.run(debug=True, host='0.0.0.0', port=5001)