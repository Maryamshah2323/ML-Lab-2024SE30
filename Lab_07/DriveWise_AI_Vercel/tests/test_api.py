from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_homepage_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "DriveWise AI" in response.text


def test_static_assets_are_served():
    css = client.get("/static/styles.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200 and "--navy" in css.text
    assert js.status_code == 200 and "loadOptions" in js.text


def test_health_reports_model_ready():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_options_match_supported_training_models():
    response = client.get("/options")
    assert response.status_code == 200
    body = response.json()
    names = [x["model"] for x in body["models"]]
    assert names == ["Mehran VXR", "Alto", "Cultus VXR", "City IVTEC", "Corolla GLI"]
    assert "Civic" in [x["model"] for x in body["unavailable_models"]]
    assert body["years"][0] == 2005 and body["years"][-1] == 2018


def test_prediction_returns_pkr_estimate():
    response = client.post("/predict", json={
        "model": "Civic", "brand": "Honda", "year": 2014, "km": 85000, "fuel": "Petrol"
    })
    assert response.status_code == 422  # Civic has no exact filtered training rows.

    response = client.post("/predict", json={
        "model": "Corolla GLI", "brand": "Toyota", "year": 2014, "km": 85000, "fuel": "Petrol"
    })
    assert response.status_code == 200
    body = response.json()
    assert body["estimate_lakh"] > 0
    assert body["currency"] == "PKR"
    assert body["unit"] == "lakh"
    assert body["typical_test_mae_lakh"] == 1.06


def test_invalid_values_are_rejected():
    bad_year = client.post("/predict", json={
        "model": "Alto", "brand": "Suzuki", "year": 2022, "km": 85000, "fuel": "Petrol"
    })
    bad_brand = client.post("/predict", json={
        "model": "Alto", "brand": "Honda", "year": 2014, "km": 85000, "fuel": "Petrol"
    })
    assert bad_year.status_code == 422
    assert bad_brand.status_code == 422
