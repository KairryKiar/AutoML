import requests
import json
import time

BASE_URL = 'http://localhost:5001'

def set_traffic(split_ratio):
    print(f"--- Устанавливаем распределение трафика: {split_ratio} ---")
    try:
        response = requests.post(f"{BASE_URL}/traffic", json={'split': split_ratio})
        if response.status_code != 200:
            print(f"Ошибка настройки трафика: {response.text}")
    except Exception as e:
        print(f"Сервер недоступен: {e}")

def make_prediction(user_id):
    payload = {
        "user_id": user_id,
        "features": {
            "Id": 1, "WeekofPurchase": 237, "StoreID": 1, "PriceCH": 1.75, "PriceMM": 1.99,
            "DiscCH": 0.0, "DiscMM": 0.0, "SpecialCH": 0, "SpecialMM": 0, "LoyalCH": 0.5,
            "SalePriceMM": 1.99, "SalePriceCH": 1.75, "PriceDiff": 0.24, "Store7": 0,
            "PctDiscMM": 0.0, "PctDiscCH": 0.0, "ListPriceDiff": 0.24, "STORE": 1
        }
    }
    
    try:
        response = requests.post(f"{BASE_URL}/predict", json=payload)
        if response.status_code == 200:
            data = response.json()
            model_name = data.get('model_used', 'Unknown').lower() 
            print(f"Использованная модель: {model_name}")
        else:
            print(f"Ошибка 500: {response.text}")
    except Exception as e:
        print(f"Ошибка выполнения: {e}")

if __name__ == "__main__":
    set_traffic(0.0)
    time.sleep(0.5)
    make_prediction(user_id="user_prod")
    
    print("")
    
    set_traffic(0.5)
    time.sleep(0.5)
    make_prediction(user_id="user_random")