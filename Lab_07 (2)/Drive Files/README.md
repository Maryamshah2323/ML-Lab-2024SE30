# DriveWise AI — Pakistan Used Car Price Estimator

A local full-stack project built from `pakistan_used_cars_clean.csv`. The browser UI and FastAPI backend are served from the same origin, so there is **no third-party API key or external API connection** required.

## Run on Windows
1. Extract the ZIP.
2. Install Python 3.10–3.12.
3. Double-click `run_windows.bat`.
4. Wait for package installation and the server startup message.
5. Open http://127.0.0.1:8000 in your browser.
6. API documentation: http://127.0.0.1:8000/docs

## Run on macOS / Linux
```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```
Then open http://127.0.0.1:8000.

## API routes
- `GET /health` — backend/model status
- `GET /options` — valid form choices derived from the dataset
- `POST /predict` — validated car details and estimated PKR price
- `GET /docs` — interactive API documentation

## Model and data
- Dataset rows: 20,484
- Model: scikit-learn Pipeline with median imputation, one-hot encoding (`handle_unknown=ignore`) and Random Forest regression.
- Missing mileage values are handled by the saved preprocessing pipeline.
- Holdout MAE: PKR 164,432
- Holdout R²: 0.573
- The final model is refitted on all dataset rows after holdout evaluation.

## Important
The estimate is an educational approximation based on historical listings, not a guaranteed selling price or professional valuation. Data coverage and market conditions affect accuracy.

## Project structure
- `app/main.py` — FastAPI backend
- `app/static/` — responsive website, CSS, JS and generated hero visual
- `models/` — trained model, options/metadata and evaluation metrics
- `data/` — supplied cleaned dataset
- `tests/` — smoke tests
- `source_files/` — original lab reference files (when supplied)
