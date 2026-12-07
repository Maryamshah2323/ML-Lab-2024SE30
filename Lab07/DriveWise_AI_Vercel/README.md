# DriveWise AI — Lab 07 (GitHub → Vercel)

Pakistan Used Car Price Predictor. The website is served as static files from `public/`, while the FastAPI backend runs as a Vercel Python Function from the root `main.py` entrypoint. Both use the same Vercel deployment URL.

## Project structure

- `main.py` — FastAPI application and `/api/*` endpoints (Vercel entrypoint).
- `public/index.html` — website homepage.
- `public/styles.css` — responsive styling.
- `public/app.js` — frontend JavaScript; sends same-origin requests to `/api`.
- `public/car-hero.png` — photorealistic car hero image.
- `saved-model/model.joblib` — saved Lab 06 preprocessing + regression pipeline.
- `saved-model/*.json` — model metadata, metrics and input schema.
- `pakistan_used_cars_clean.csv` and `Lab06_*.ipynb` — original lab materials retained in the GitHub source repository; excluded from the Vercel deployment bundle to keep it smaller.
- `train_model.py` — optional model-training script for local use.

## Deploy directly from GitHub to Vercel

1. Extract this ZIP file.
2. Create a GitHub repository and upload the **contents** of the `DriveWise_AI_Vercel` folder (not an extra enclosing folder).
3. In Vercel, choose **Add New → Project**, import that GitHub repository, and keep the project **Root Directory** as `./`.
4. Framework Preset: choose **FastAPI** if Vercel asks; otherwise let Vercel detect it.
5. Do not set a custom Build Command or Output Directory. Keep the default install/build settings.
6. Deploy. Every new push to the connected GitHub branch triggers a new deployment.

## Verify after deployment

Replace `YOUR-VERCEL-DOMAIN` with the domain shown by Vercel:

- Website: `https://YOUR-VERCEL-DOMAIN/`
- API status: `https://YOUR-VERCEL-DOMAIN/api/health`
- Car choices: `https://YOUR-VERCEL-DOMAIN/api/options`
- API documentation: `https://YOUR-VERCEL-DOMAIN/docs`

The health endpoint should return `{"status":"ok","model_loaded":true}`. Then submit a sample car in the website to test the prediction.

## Sample prediction request

`POST /api/predict` with JSON:

```json
{
  "model": "Civic",
  "year": 2016,
  "km_driven": 85000,
  "fuel": "Petrol"
}
```

The response contains the estimated price in PKR and lakh. The prediction is an educational estimate, not a guaranteed market value.

## Local testing

Use Python 3.12 and install the pinned packages:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/`. API routes use `/api/health`, `/api/options`, and `/api/predict`.

## Important notes

- The saved model was trained with scikit-learn 1.8.0; `requirements.txt` pins the matching version to avoid model compatibility warnings.
- The model uses the fixed reference year 2025 to stay consistent with the supplied Lab 06 work.
- No live URL is included because Vercel creates it only after importing and deploying from your own GitHub/Vercel account.


## Vercel deployment notes

- Import this repository from GitHub with the project root as the Root Directory.
- Keep the root `main.py`, `requirements.txt`, `.python-version`, `saved-model/`, and `public/` paths unchanged.
- Vercel detects the FastAPI application from `main.py`; no custom Build Command or Output Directory is required.
- Files in `public/` (HTML assets, CSS, JavaScript, and the car image) are served by Vercel's static CDN. The FastAPI `/` route returns `public/index.html`; API endpoints remain under `/api/`.
- After deployment, check `/`, `/api/health`, `/api/options`, and `/docs` (interactive API documentation).
- If the page is still blank, inspect the Vercel Deployment Build Logs and Runtime Logs and share the deployment URL plus the first red error. Do not add environment variables unless the logs identify a missing one.
