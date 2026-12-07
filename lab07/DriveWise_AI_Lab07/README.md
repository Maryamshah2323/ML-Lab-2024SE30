# DriveWise AI — Lab 07 Pakistan Used Cars Price Predictor

A small web application that reuses the Lab 06 Multiple Linear Regression model to estimate used-car prices.

## Project files

- `pakistan_used_cars_clean.csv` — dataset used by Lab 06.
- `train_model.py` — prepares the data using the Lab 06 rules, trains the model, and saves it.
- `saved-model/model.joblib` — saved preprocessing + regression pipeline.
- `saved-model/metadata.json`, `metrics.json`, `input_schema.json` — model notes and evaluation.
- `api/main.py` — FastAPI backend (`/options`, `/health`, `/predict`).
- `ui/` — HTML, CSS and JavaScript frontend.

## 1. Install

Use Python 3.10 or newer. Open a terminal in this project folder:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## 2. Train and save the Lab 06 model

Make sure `pakistan_used_cars_clean.csv` is in the project root, then run:

```bash
python train_model.py
```

This creates `saved-model/model.joblib` and the JSON metadata files. The script follows the notebook's filters and features: Age, KM_k, CNG and the six canonical car models. It uses the notebook's reference year 2025 and 80/20 split with random_state=42.

## 3. Run locally

```bash
uvicorn api.main:app --reload
```

Open the website:
- `http://127.0.0.1:8000/ui/`

Test the API:
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/options`

The website form sends a POST request to `/predict`. The website and API are served by the same FastAPI app, so the frontend uses a same-origin API URL. The CNG indicator is encoded as `1` for CNG and `0` for Petrol.

## 4. Example API request

```json
{
  "model": "Civic",
  "year": 2016,
  "km_driven": 85000,
  "fuel": "Petrol"
}
```

The response includes the estimated price in PKR and lakh. It is an approximate estimate, not a guaranteed market price.

## 5. Deploy on Render

1. Create a GitHub repository and upload the contents of this folder.
2. Sign in to Render and choose **New → Blueprint** (or create a Web Service).
3. Connect the GitHub repository.
4. If using the Blueprint, Render reads `render.yaml`. The build command installs dependencies and trains the model; the start command launches FastAPI.
5. Wait for deployment to finish.
6. Open the service URL with `/ui/` for the website, `/docs` for API documentation, and `/health` to check readiness.
7. Submit the deployed public URL and the complete project code/ZIP.

Example URL format only (not a real deployed URL):
`https://your-service-name.onrender.com/ui/`

## Important

- A public deployment URL is created only after you deploy this project from your own Render/GitHub account. No URL is fabricated here.
- The saved model is a Python/joblib artifact. Keep the training and serving scikit-learn versions compatible.
- For a public production service, restrict CORS to your actual frontend domain and add authentication/rate limiting if needed.
- The model was trained from historical listings and uses the fixed reference year from Lab 06. Its estimate may differ from current market prices.
