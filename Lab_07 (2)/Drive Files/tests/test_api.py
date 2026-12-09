from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_options():
    response = client.get("/options")
    assert response.status_code == 200
    assert "Brand" in response.json()

def test_predict():
    options = client.get("/options").json()
    payload = {
        "Brand": options["Brand"][0],
        "Condition": options["Condition"][0],
        "Fuel": options["Fuel"][0],
        "Model": options["Model"][0],
        "Registered_City": options["Registered City"][0],
        "Transaction_Type": options["Transaction Type"][0],
        "Year": 2015,
        "KMs_Driven": 85000
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["estimate_pkr"] >= 0
