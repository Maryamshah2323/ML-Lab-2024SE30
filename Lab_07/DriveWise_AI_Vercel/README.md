# DriveWise AI — Used-Car Price Estimator

A complete Lab 07 application that loads the saved Lab 06 Multiple Linear Regression model, serves it through FastAPI, and connects a responsive HTML/CSS/JavaScript form to the API.

## Included in this folder

```text
DriveWise_AI/
├── main.py                         # FastAPI app and /options, /health, /predict
├── feature_engineering.py          # Lab 06-compatible feature transformation
├── train_model.py                  # Rebuilds and saves the model from the CSV
├── requirements.txt                # Vercel runtime dependencies
├── requirements-training.txt       # Runtime + local testing/development tools
├── .python-version                 # Pins Python 3.12 for Vercel
├── .gitignore
├── .vercelignore
├── public/
│   ├── index.html                  # Website structure
│   ├── styles.css                  # Responsive styling
│   └── app.js                      # Same-origin API connection and UI logic
├── saved-model/
│   ├── model.joblib                # Trained scikit-learn Pipeline
│   ├── metadata.json               # Model, dataset and software details
│   ├── input_schema.json           # Input and feature definitions
│   └── metrics.json                # Held-out test metrics
├── data/
│   └── pakistan_used_cars_clean.csv
├── tests/
│   └── test_api.py                 # API, UI asset and prediction tests
└── docs/
    └── PROJECT_ACCURACY.md         # Dataset facts and limitations
```

## Run locally

Python 3.12 is recommended.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-training.txt
python -m pytest -q
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` for the website and `http://127.0.0.1:8000/docs` for interactive API documentation.

### Re-train the model (optional)

The included `saved-model/model.joblib` is already trained. If you intentionally change the dataset or training code, run:

```powershell
python train_model.py
python -m pytest -q
```

This recreates `model.joblib`, `metadata.json`, `input_schema.json`, and `metrics.json` under `saved-model/`.

## Deploy on Vercel through GitHub

This is a standard FastAPI project. Vercel's Python runtime recognizes a top-level `main.py` containing `app = FastAPI()` and installs packages from `requirements.txt`; `.python-version` selects Python 3.12. No separate API host, API key, database, or environment variable is required for the included features. The website calls relative paths on the same domain (`/options`, `/health`, `/predict`), so there is no cross-origin API URL to configure.

1. Extract this ZIP file.
2. Put the contents of the `DriveWise_AI` folder in a GitHub repository. The important point is that `main.py`, `requirements.txt`, `.python-version`, `public/`, and `saved-model/` must all be in the selected Vercel Root Directory.
3. In Vercel, choose **Add New → Project** and import that GitHub repository.
4. If the repository contains only this project, set **Root Directory** to `./`. If you keep it inside the existing university repository, set Root Directory to the folder path where this `main.py` lives (for example `Lab07/DriveWise_AI`).
5. Let Vercel detect the FastAPI framework and use its default install/build settings. Do not set a custom Output Directory or replace the Python install command.
6. Deploy. After deployment, open these checks on the same deployment domain:
   - `/` — website
   - `/health` — API and saved-model status; `model_loaded` should be `true`
   - `/options` — supported models, years and fuel choices
   - `/docs` — FastAPI documentation
7. On the website, choose a supported car and submit one prediction. The page status should say **API and model connected**.

If a deployment fails, inspect the Vercel Build Logs first. If the page opens but `model_loaded` is false, check that `saved-model/model.joblib` and `feature_engineering.py` were committed inside the Root Directory. Keep the runtime package versions in `requirements.txt` unchanged unless you retrain and retest the saved model with the new versions.

## API contract

- `GET /options` — supported choices and training-data ranges.
- `GET /health` — confirms whether the saved model loaded.
- `POST /predict` — accepts JSON such as:

```json
{
  "brand": "Toyota",
  "model": "Corolla GLI",
  "year": 2014,
  "km": 85000,
  "fuel": "Petrol"
}
```

The response contains `estimate_lakh`, `estimate_pkr`, the typical held-out test MAE, and a warning. `/api/options`, `/api/health`, and `/api/predict` are also available as aliases.

## Accuracy and scope

The model is a learning-project estimator, not a live market-price feed. It is trained on the supplied historical CSV after the exact filters documented in Lab 06. The model metrics are from one held-out 20% test split (`random_state=42`), not a guarantee that every individual estimate will be accurate. See `docs/PROJECT_ACCURACY.md` for details.
