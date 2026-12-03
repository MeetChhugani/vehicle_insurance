#!/usr/bin/env python3
"""Compact Vercel API for the Car.ly prediction demo."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
BUNDLE = joblib.load(ROOT / "model_bundle.joblib")
MODEL = BUNDLE["model"]
REPORT = BUNDLE["report"]
BACKGROUND = BUNDLE["background"]

FEATURES = [
    "Month", "WeekOfMonth", "DayOfWeek", "Make", "AccidentArea",
    "DayOfWeekClaimed", "MonthClaimed", "WeekOfMonthClaimed", "Sex",
    "MaritalStatus", "Age", "Fault", "VehicleCategory", "VehiclePrice",
    "RepNumber", "Deductible", "DriverRating", "Days_Policy_Accident",
    "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle",
    "AgeOfPolicyHolder", "PoliceReportFiled", "WitnessPresent", "AgentType",
    "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars", "Year",
    "BasePolicy", "Policy realtion with Base",
]

MAPS = {
    "DayOfWeek": {v: i for i, v in enumerate(("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"))},
    "DayOfWeekClaimed": {**{v: i for i, v in enumerate(("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"))}, "0": 0},
    "Make": dict(zip(("Honda", "Toyota", "Ford", "Mazda", "Chevrolet", "Pontiac", "Accura", "Dodge", "Mercury", "Jaguar", "Nisson", "VW", "Saab", "Saturn", "Porche", "BMW", "Mecedes", "Ferrari", "Lexus"), range(19))),
    "VehicleCategory": {"Sport": 0, "Sedan": 1, "Utility": 2},
    "MaritalStatus": {"Widow": 0, "Single": 1, "Married": 2, "Divorced": 3},
    "BasePolicy": {"Liability": 0, "Collision": 1, "All Perils": 2},
    "Year": {"1994": 1994, "1995": 1995, "1996": 1996},
    "NumberOfSuppliments": {"none": 0, "1 to 2": 1.5, "3 to 5": 4, "more than 5": 6},
    "NumberOfCars": {"1 vehicle": 1, "2 vehicles": 2, "3 to 4": 3.5, "5 to 8": 6.5, "more than 8": 10},
    "AddressChange_Claim": {"no change": 0, "under 6 months": 0.3, "1 year": 1, "2 to 3 years": 2.5, "4 to 8 years": 6},
    "PastNumberOfClaims": {"none": 0, "1": 1, "2 to 4": 3, "more than 4": 7},
    "AgeOfVehicle": {"new": 0, "2 years": 2, "3 years": 3, "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7, "more than 7": 10},
    "AgeOfPolicyHolder": {"16 to 17": 16.5, "18 to 20": 19, "21 to 25": 23, "26 to 30": 28, "31 to 35": 33, "36 to 40": 38, "41 to 50": 45.5, "51 to 65": 58, "over 65": 69},
    "Days_Policy_Accident": {"none": 0, "1 to 7": 4, "8 to 15": 11.5, "15 to 30": 22.5, "more than 30": 38},
    "Days_Policy_Claim": {"none": 0, "8 to 15": 11.5, "15 to 30": 22.5, "more than 30": 38},
    "VehiclePrice": {"less than 20000": 15000, "20000 to 29000": 24500, "30000 to 39000": 34500, "40000 to 59000": 44500, "60000 to 69000": 64500, "more than 69000": 74500},
}
MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), start=1)}


DISPLAY_NAMES = {
    "Month": "Accident month", "WeekOfMonth": "Accident week of month",
    "DayOfWeek": "Day of accident", "Make": "Vehicle make",
    "AccidentArea": "Accident area", "DayOfWeekClaimed": "Claim filing weekday",
    "MonthClaimed": "Claim filing month", "WeekOfMonthClaimed": "Claim filing week",
    "Sex": "Driver sex", "MaritalStatus": "Marital status", "Age": "Driver age",
    "Fault": "Fault assignment", "VehicleCategory": "Vehicle category",
    "VehiclePrice": "Vehicle price band", "RepNumber": "Policy representative",
    "Deductible": "Deductible", "DriverRating": "Driver rating",
    "Days_Policy_Accident": "Policy-to-accident interval",
    "Days_Policy_Claim": "Policy-to-claim interval",
    "PastNumberOfClaims": "Past claim count", "AgeOfVehicle": "Vehicle age",
    "AgeOfPolicyHolder": "Policyholder age band", "PoliceReportFiled": "Police report filed",
    "WitnessPresent": "Witness present", "AgentType": "Agent type",
    "NumberOfSuppliments": "Supplementary reports", "AddressChange_Claim": "Address-change interval",
    "NumberOfCars": "Cars on policy", "Year": "Accident year", "BasePolicy": "Base policy",
    "Policy realtion with Base": "Policy type matches category + base policy",
}

INPUT_LABELS = {
    **DISPLAY_NAMES,
    "Fault": "Fault assignment",
    "AccidentArea": "Accident happened in an urban area",
    "Policy realtion with Base": "Combined policy-type match",
    "Sex": "Driver sex", "PoliceReportFiled": "Police report filed",
    "WitnessPresent": "Witness present", "AgentType": "Agent type",
}


def model_score(model, claim: pd.DataFrame) -> tuple[float, str]:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(claim)[0][list(model.classes_).index(1)]), "fraud-class model score"
    margin = float(np.asarray(model.decision_function(claim)).ravel()[0])
    margin = float(np.clip(margin, -30, 30))
    return 1 / (1 + np.exp(-margin)), "transformed decision score (not a probability)"


def shap_explanation(model, claim: pd.DataFrame, training_features: pd.DataFrame) -> dict:
    """Return per-claim SHAP contributions for the fraud-class score."""
    import shap

    if training_features is None or len(training_features) == 0:
        raise RuntimeError("Training reference data is not available for SHAP.")
    if isinstance(training_features, pd.DataFrame):
        background = training_features.sample(min(32, len(training_features)), random_state=17).to_numpy()
    else:
        background = np.asarray(training_features)
    supports_probability = hasattr(model, "predict_proba")
    tree_model = model.__class__.__name__ == "RandomForestClassifier"

    if tree_model:
        try:
            explainer = shap.TreeExplainer(
                model,
                data=background,
                feature_perturbation="interventional",
                model_output="probability" if supports_probability else "raw",
            )
            raw_values = explainer.shap_values(claim, check_additivity=False)
            base = np.asarray(explainer.expected_value)
        except Exception:
            tree_model = False

    if not tree_model:
        def score_function(rows):
            frame = pd.DataFrame(rows, columns=FEATURES)
            if supports_probability:
                return model.predict_proba(frame)[:, list(model.classes_).index(1)]
            return np.asarray(model.decision_function(frame)).reshape(-1)

        explainer = shap.PermutationExplainer(score_function, background)
        explanation = explainer(claim, max_evals=2 * len(FEATURES) + 1)
        raw_values = explanation.values
        base = np.asarray(explanation.base_values).reshape(-1)

    values = np.asarray(raw_values)
    if isinstance(raw_values, list):
        class_index = list(model.classes_).index(1)
        values = np.asarray(raw_values[class_index])
    elif values.ndim == 3:
        class_index = list(model.classes_).index(1)
        if values.shape[-1] == len(model.classes_):
            values = values[:, :, class_index]
        elif values.shape[1] == len(model.classes_):
            values = values[:, class_index, :]
    values = values.reshape(-1, len(FEATURES))[0]
    if base.size > 1:
        base_value = float(base[list(model.classes_).index(1)])
    else:
        base_value = float(base.reshape(-1)[0])

    output = []
    for index in np.argsort(np.abs(values))[::-1][:5]:
        amount = float(values[index])
        if abs(amount) < 1e-8:
            continue
        feature = FEATURES[int(index)]
        output.append({
            "feature": feature,
            "label": INPUT_LABELS[feature],
            "value": describe_input(feature, float(claim.iloc[0][feature])),
            "direction": "increased" if amount > 0 else "decreased",
            "impact": abs(amount),
            "display_impact": f"{abs(amount)*100:.1f} percentage points" if supports_probability else f"{abs(amount):.3f} score units",
            "explanation": "pushed the model toward the fraud-labeled class" if amount > 0 else "pushed the model away from the fraud-labeled class",
        })
    return {
        "features": output,
        "baseline": base_value,
        "baseline_display": f"{base_value*100:.1f}%" if supports_probability else f"{base_value:.3f}",
        "score_kind": "fraud-class model score" if supports_probability else "model decision score",
        "method": "SHAP TreeExplainer" if tree_model else "SHAP PermutationExplainer",
    }


def describe_input(feature: str, value: float) -> str:
    if feature in ("Month", "MonthClaimed"):
        return "Unrecorded (0)" if int(value) == 0 else list(MONTHS)[int(value) - 1]
    if feature in ("DayOfWeek", "DayOfWeekClaimed"):
        return ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")[int(value)]
    if feature == "Make":
        return list(MAPS["Make"])[int(value)]
    if feature == "VehicleCategory":
        return list(MAPS[feature])[int(value)]
    if feature == "MaritalStatus":
        return list(MAPS[feature])[int(value)]
    if feature == "RepNumber":
        return str(int(value))
    if feature == "Deductible":
        return f"${int(value)}"
    if feature == "BasePolicy":
        return list(MAPS[feature])[int(value)]
    if feature == "AgeOfVehicle":
        return next((str(k) for k, v in MAPS[feature].items() if float(v) == value), str(value))
    if feature == "AgeOfPolicyHolder":
        return next((str(k) for k, v in MAPS[feature].items() if float(v) == value), str(value))
    if feature == "VehiclePrice":
        return next((str(k) for k, v in MAPS[feature].items() if float(v) == value), str(value))
    if feature in ("Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims", "NumberOfSuppliments", "AddressChange_Claim", "NumberOfCars"):
        return next((str(k) for k, v in MAPS[feature].items() if float(v) == value), str(value))
    if feature in ("AccidentArea", "Sex", "Fault", "PoliceReportFiled", "WitnessPresent", "AgentType", "Policy realtion with Base"):
        if feature == "AccidentArea": return "Urban" if value else "Rural"
        if feature == "Sex": return "Male" if value else "Female"
        if feature == "Fault": return "Policy holder" if value else "Third party"
        if feature in ("PoliceReportFiled", "WitnessPresent"): return "Yes" if value else "No"
        if feature == "AgentType": return "Internal" if value else "External"
        return "Matched" if value else "Not matched"
    return str(int(value)) if value.is_integer() else str(value)


def prepare_claim(payload: dict) -> pd.DataFrame:
    def val(name):
        value = payload.get(name)
        if value is None or str(value).strip() == "":
            raise ValueError(f"Please complete the {name} field.")
        return str(value).strip()

    encoded = {key: MAPS[key][val(key)] for key in MAPS}
    encoded.update({"Month": MONTHS[val("Month")], "MonthClaimed": MONTHS[val("MonthClaimed")]})
    encoded.update({key: int(val(key)) for key in ("WeekOfMonth", "WeekOfMonthClaimed", "Age", "RepNumber", "Year", "Deductible", "DriverRating")})
    encoded["AccidentArea"] = {"Urban": 1, "Rural": 0}[val("AccidentArea")]
    encoded["Sex"] = {"Male": 1, "Female": 0}[val("Sex")]
    encoded["Fault"] = {"Policy Holder": 1, "Third Party": 0}[val("Fault")]
    encoded["PoliceReportFiled"] = {"Yes": 1, "No": 0}[val("PoliceReportFiled")]
    encoded["WitnessPresent"] = {"Yes": 1, "No": 0}[val("WitnessPresent")]
    encoded["AgentType"] = {"External": 0, "Internal": 1}[val("AgentType")]
    # Build the exact string the notebook uses in its source-data relationship check.
    category_label = val("VehicleCategory")
    encoded["Policy realtion with Base"] = int(val("PolicyType") == f"{category_label} - {val('BasePolicy')}")
    return pd.DataFrame([[encoded[key] for key in FEATURES]], columns=FEATURES)





app = FastAPI(title="Car.ly claim prediction demo", docs_url=None, redoc_url=None)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "prediction-demo.html")


@app.get("/prediction-demo.css", include_in_schema=False)
def stylesheet():
    return FileResponse(ROOT / "prediction-demo.css", media_type="text/css")


@app.get("/prediction-demo.js", include_in_schema=False)
def javascript():
    return FileResponse(ROOT / "prediction-demo.js", media_type="application/javascript")


@app.get("/api/status")
def status():
    selected_model = REPORT["best_model"]
    return {"ready": True, "model": selected_model, "accuracy": REPORT["accuracy"][selected_model]}


@app.post("/api/predict")
def predict(payload: dict):
    try:
        claim = prepare_claim(payload)
        predicted = int(MODEL.predict(claim)[0])
        score, score_label = model_score(MODEL, claim)
        shap_result = shap_explanation(MODEL, claim, BACKGROUND)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid claim details: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction could not be completed: {exc}") from exc

    selected_model = REPORT["best_model"]
    return {
        "class": predicted,
        "model": selected_model,
        "accuracy": REPORT["accuracy"][selected_model],
        "fraud_score": round(score * 100, 1),
        "score_label": score_label,
        "shap_baseline": shap_result["baseline_display"],
        "explanation_method": shap_result["method"],
        "explanation": shap_result["features"],
        "note": "Model output based on historical training data; this score is not proof of fraud or a calibrated real-world probability.",
    }
