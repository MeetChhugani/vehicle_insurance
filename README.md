# Car.ly claim prediction demo

A one-page Vercel app for vehicle insurance claim prediction. It uses the highest-accuracy classifier from the project training run (Random Forest) and provides per-claim SHAP explanations.

## Deploy on Vercel

Import this GitHub repository as a Vercel project and deploy the `main` branch. `app.py` exports the FastAPI entry point. Vercel serves the claim form at `/` and predictions at `/api/predict`.

The deployed function loads the pre-trained Random Forest and a small SHAP reference sample. It does not train models or bundle the full training CSV at request time.

## Run locally

Requirements: Python 3.12.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open http://localhost:8000.

The score and SHAP explanation describe the model's patterns in historical records. They do not prove fraud or give a calibrated real-world probability.
