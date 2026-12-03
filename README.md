# Car.ly claim prediction demo

A one-page claim prediction demo deployed as a FastAPI app on Vercel. It trains the seven classifiers from the project notebook, selects the highest held-out accuracy model automatically, and explains each result with SHAP.

## Deploy on Vercel

Import this GitHub repository as a Vercel project and deploy the `main` branch. The Python entry point is `app.py`; Vercel serves the claim form from `/` and the prediction endpoint at `/api/predict`.

The first prediction in a fresh serverless instance trains the classifiers. Later requests served by that warm instance reuse its trained model.

## Run locally

Requirements: Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://localhost:8000.

The model score and SHAP explanation describe behavior learned from historical records. They do not prove fraud or provide a calibrated real-world probability.
