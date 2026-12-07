"""Quick smoke test: run after training with `python test_local.py`."""
from api.main import load_saved_model, health, predict, CarInput

load_saved_model()
assert health()["model_loaded"] is True
result = predict(CarInput(model="Civic", year=2016, km_driven=85000, fuel="Petrol"))
assert "estimated_price_pkr" in result
print("API model test passed.")
print("Sample estimate:", result["estimated_price_lakh"], "lakh PKR")
