"""Smoke test the FastAPI routes, model prediction, and website assets."""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

assert client.get("/").status_code == 200
assert "DriveWise AI" in client.get("/").text
assert client.get("/styles.css").status_code == 200
assert client.get("/app.js").status_code == 200

health = client.get("/api/health")
assert health.status_code == 200 and health.json()["model_loaded"] is True
options = client.get("/api/options").json()
assert len(options["models"]) == 6

for fuel in ("Petrol", "CNG"):
    response = client.post("/api/predict", json={
        "model": "Civic", "year": 2016, "km_driven": 85000, "fuel": fuel
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["estimated_price_pkr"] > 0
    assert data["car"]["fuel"] == fuel

bad_fuel = client.post("/api/predict", json={
    "model": "Civic", "year": 2016, "km_driven": 85000, "fuel": "Diesel"
})
assert bad_fuel.status_code == 422

print("PASS: homepage, static assets, health, options, Petrol prediction, CNG prediction, validation")
