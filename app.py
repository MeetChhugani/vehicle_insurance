#!/usr/bin/env python3
"""Car.ly prediction page and FastAPI endpoint for Vercel."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fraud_oracle.csv"
TRAINING_FEATURES: pd.DataFrame | None = None
TRAINING_LABELS: pd.Series | None = None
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


def source_frame() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    # Reproduce the notebook's intended relationship feature before dropping PolicyType.
    # Cell 21 compares the untouched PolicyType string to category + base policy;
    # cell 23 drops PolicyType and cell 35 maps category afterwards.
    df["Policy realtion with Base"] = (df["PolicyType"] == df["VehicleCategory"] + " - " + df["BasePolicy"]).astype(int)
    df = df.drop(columns=["PolicyType", "PolicyNumber", "Unnamed: 33", "Unnamed: 34", "Statement"], errors="ignore")
    df["DayOfWeekClaimed"] = df["DayOfWeekClaimed"].map(MAPS["DayOfWeekClaimed"])
    for col in ("Month", "MonthClaimed"):
        df[col] = df[col].map(MONTHS)
    # The notebook retained its single source placeholder as integer 0.
    df["MonthClaimed"] = df["MonthClaimed"].fillna(0)
    df["DayOfWeekClaimed"] = df["DayOfWeekClaimed"].replace({"0": 0})
    for col in ("DayOfWeek", "Make", "VehicleCategory", "MaritalStatus", "BasePolicy", "NumberOfSuppliments", "NumberOfCars", "AddressChange_Claim", "PastNumberOfClaims", "AgeOfVehicle", "AgeOfPolicyHolder", "Days_Policy_Accident", "Days_Policy_Claim", "VehiclePrice"):
        df[col] = df[col].map(MAPS[col])
    df["AccidentArea"] = df["AccidentArea"].map({"Urban": 1, "Rural": 0})
    df["Sex"] = df["Sex"].map({"Male": 1, "Female": 0})
    df["Fault"] = df["Fault"].map({"Policy Holder": 1, "Third Party": 0})
    for col in ("PoliceReportFiled", "WitnessPresent"):
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["AgentType"] = df["AgentType"].map({"External": 0, "Internal": 1})
    for col in ("WeekOfMonth", "WeekOfMonthClaimed", "Age", "RepNumber", "Deductible", "DriverRating", "Year"):
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["FraudFound_P"] = pd.to_numeric(df["FraudFound_P"], errors="raise").astype(int)
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="raise")
    return df


def train_models() -> tuple[dict[str, object], dict, pd.DataFrame, pd.Series]:
    df = source_frame()
    x, y = df[FEATURES], df["FraudFound_P"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
    models: dict[str, object] = {}
    scores: dict[str, float] = {}
    models["Support Vector"] = SVC().fit(x_train, y_train)
    models["Naive Bayes"] = GaussianNB().fit(x_train, y_train)
    errors = []
    for neighbors in range(1, 30):
        candidate = KNeighborsClassifier(n_neighbors=neighbors).fit(x_train, y_train)
        errors.append(float((candidate.predict(x_test) != y_test).mean()))
    best_neighbors = errors.index(min(errors)) + 1
    models["K Nearest Neighbours"] = KNeighborsClassifier(n_neighbors=best_neighbors).fit(x_train, y_train)

    best_tree_seed, best_tree_score = 0, -1.0
    for seed in range(200):
        candidate = DecisionTreeClassifier(random_state=seed).fit(x_train, y_train)
        score = accuracy_score(y_test, candidate.predict(x_test))
        if round(score * 100, 2) > round(best_tree_score * 100, 2):
            best_tree_seed, best_tree_score = seed, score
    models["Decision Tree"] = DecisionTreeClassifier(random_state=best_tree_seed).fit(x_train, y_train)

    # Match notebook cells 92–94: select the best of 10 Random Forest seeds
    # using its original held-out split, then fit it to the training rows.
    best_forest_seed, best_forest_score = 0, -1.0
    for seed in range(10):
        candidate = RandomForestClassifier(random_state=seed)
        candidate.fit(x_train, y_train)
        candidate_score = accuracy_score(y_test, candidate.predict(x_test))
        if round(candidate_score * 100, 2) > round(best_forest_score * 100, 2):
            best_forest_seed, best_forest_score = seed, candidate_score
    models["Random Forest"] = RandomForestClassifier(random_state=best_forest_seed).fit(x_train, y_train)
    models["XGBoost"] = XGBClassifier().fit(x_train, y_train)
    models["Logistic Regression"] = LogisticRegression().fit(x_train, y_train)

    for name, model in models.items():
        scores[name] = float(accuracy_score(y_test, model.predict(x_test)))
    positive_count = int(y.sum())
    report = {
        "accuracy": {name: round(score * 100, 2) for name, score in scores.items()},
        "best_model": max(scores, key=scores.get),
        "random_forest_seed": best_forest_seed,
        "random_forest_accuracy": round(best_forest_score * 100, 2),
        "test_records": len(y_test),
        "fraud_records": positive_count,
        "records": len(df),
        "features": len(FEATURES),
    }
    training_features = x_train.reset_index(drop=True)
    training_labels = y_train.reset_index(drop=True)
    return models, report, training_features, training_labels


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


CATEGORICAL_FEATURES = {
    "Month", "DayOfWeek", "Make", "AccidentArea", "DayOfWeekClaimed", "MonthClaimed",
    "Sex", "MaritalStatus", "Fault", "VehicleCategory", "VehiclePrice", "RepNumber",
    "Deductible", "DriverRating", "Days_Policy_Accident", "Days_Policy_Claim",
    "PastNumberOfClaims", "AgeOfVehicle", "AgeOfPolicyHolder", "PoliceReportFiled",
    "WitnessPresent", "AgentType", "NumberOfSuppliments", "AddressChange_Claim",
    "NumberOfCars", "Year", "BasePolicy", "Policy realtion with Base",
}


def explain_prediction(model, claim: pd.DataFrame, selected_model: str, predicted_class: int | None = None) -> list[dict]:
    """Single-feature contrast against typical training claims from the other class."""
    if TRAINING_FEATURES is None or TRAINING_LABELS is None:
        return []
    if predicted_class is None:
        predicted_class = int(model.predict(claim)[0])
    opposite_class = 0 if predicted_class == 1 else 1
    reference = TRAINING_FEATURES.loc[TRAINING_LABELS == opposite_class]
    if reference.empty:
        return []
    baseline, _ = model_score(model, claim)
    original = claim.iloc[0]
    deltas = []
    for feature in FEATURES:
        alternatives = reference[feature]
        if feature in CATEGORICAL_FEATURES:
            counts = alternatives.value_counts()
            alternative = next((float(v) for v in counts.index if float(v) != float(original[feature])), float(original[feature]))
        else:
            alternative = float(alternatives.median())
        if alternative == float(original[feature]):
            continue
        changed = claim.copy()
        changed.loc[changed.index[0], feature] = alternative
        score_after, _ = model_score(model, changed)
        change = score_after - baseline
        if abs(change) > 1e-7:
            deltas.append({"feature": feature, "value": describe_input(feature, float(original[feature])), "reference_value": describe_input(feature, alternative), "score_after": round(score_after * 100, 1), "change": change})
    deltas.sort(key=lambda item: abs(item["change"]), reverse=True)
    contrast_label = "non-fraud-labeled" if opposite_class == 0 else "fraud-labeled"
    output = []
    for item in deltas[:5]:
        output.append({"feature": item["feature"], "label": INPUT_LABELS[item["feature"]], "value": item["value"], "reference_value": item["reference_value"], "direction": "lowered" if item["change"] < 0 else "raised", "score_after": item["score_after"], "change_points": round(abs(item["change"]) * 100, 1), "basis": f"Changing only this input to {item['reference_value']}—a typical value among {contrast_label} training examples—moved the model score to {item['score_after']}%."})
    return output


def shap_explanation(model, claim: pd.DataFrame, training_features: pd.DataFrame) -> dict:
    """Return per-claim SHAP contributions for the fraud-class score."""
    import shap

    if training_features is None or training_features.empty:
        raise RuntimeError("Training reference data is not available for SHAP.")
    background = training_features.sample(min(32, len(training_features)), random_state=17)
    supports_probability = hasattr(model, "predict_proba")
    tree_model = model.__class__.__name__ in {"RandomForestClassifier", "DecisionTreeClassifier", "XGBClassifier"}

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



def load_models() -> tuple[dict[str, object], dict, pd.DataFrame, pd.Series]:
    return train_models()


@lru_cache(maxsize=1)
def selected_model_bundle() -> tuple[object, dict, pd.DataFrame]:
    models, report, training_features, _ = load_models()
    selected_model = report["best_model"]
    return models[selected_model], report, training_features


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
    if not selected_model_bundle.cache_info().currsize:
        return {"ready": False, "message": "The top-accuracy model will be prepared on the first prediction."}
    _, report, _ = selected_model_bundle()
    selected_model = report["best_model"]
    return {"ready": True, "model": selected_model, "accuracy": report["accuracy"][selected_model]}


@app.post("/api/predict")
def predict(payload: dict):
    try:
        claim = prepare_claim(payload)
        model, report, training_features = selected_model_bundle()
        predicted = int(model.predict(claim)[0])
        score, score_label = model_score(model, claim)
        shap_result = shap_explanation(model, claim, training_features)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid claim details: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction could not be completed: {exc}") from exc

    selected_model = report["best_model"]
    return {
        "class": predicted,
        "model": selected_model,
        "accuracy": report["accuracy"][selected_model],
        "fraud_score": round(score * 100, 1),
        "score_label": score_label,
        "shap_baseline": shap_result["baseline_display"],
        "explanation_method": shap_result["method"],
        "explanation": shap_result["features"],
        "note": "Model output based on historical training data; this score is not proof of fraud or a calibrated real-world probability.",
    }


