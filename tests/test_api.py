from fastapi.testclient import TestClient
from backend.app.main import app
client = TestClient(app)

def test_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_reject_invalid_area():
    response = client.post("/api/v1/predict", json={
        "area": 0, "bedrooms": 2, "bathrooms": 1, "age": 5,
        "location": "Urban", "property_type": "Apartment"
    })
    assert response.status_code == 422
