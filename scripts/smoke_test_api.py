import requests
base = "http://127.0.0.1:8000"
print(requests.get(f"{base}/api/v1/health", timeout=5).json())
payload = {"area": 1500, "bedrooms": 3, "bathrooms": 2, "age": 5,
           "location": "Suburb", "property_type": "House"}
response = requests.post(f"{base}/api/v1/predict", json=payload, timeout=15)
print(response.status_code, response.text)
response.raise_for_status()
