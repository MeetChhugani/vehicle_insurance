#!/usr/bin/env python3
"""Car.ly Streamlit claim-prediction demo. Run: streamlit run app.py"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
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
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional",
            model_output="probability" if supports_probability else "raw",
        )
        raw_values = explainer.shap_values(claim, check_additivity=False)
        base = np.asarray(explainer.expected_value)
    else:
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



@st.cache_resource(show_spinner="Training the seven claim classifiers from the project dataset…")
def load_models() -> tuple[dict[str, object], dict, pd.DataFrame, pd.Series]:
    return train_models()



def render_app() -> None:
    st.set_page_config(page_title="Car.ly · Claim prediction", page_icon="🚗", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(r'''<style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap');
      html,body,[class*="st-"]{font-family:'DM Sans',sans-serif}.stApp{background:#f5f5f0;color:#292a24}
      [data-testid="stHeader"]{background:rgba(245,245,240,.9)}.block-container{max-width:1080px;padding:1.4rem 2rem 3rem}
      .brand{font-size:25px;font-weight:800;letter-spacing:-1.6px;color:#292a24}.brand span{color:#66832f}.kicker{font:9px 'DM Mono',monospace;letter-spacing:.12em;color:#66675e}
      .hero{padding:2rem 0 1.1rem}.hero h1{font-size:clamp(40px,5vw,62px);font-weight:650;line-height:1;letter-spacing:-.07em;margin:.55rem 0 .65rem;color:#252620!important}.hero em{font-family:Georgia,serif;color:#617d32;font-weight:500}
      .lead{font-size:13px;line-height:1.8;color:#72736a;max-width:720px}.summary{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:10px;margin:1rem 0 1.25rem}.summary-card{background:white;border:1px solid #e4e4dc;padding:12px 15px;border-radius:4px;min-height:75px}.summary-label{font:8px 'DM Mono',monospace;letter-spacing:.09em;color:#85857b;text-transform:uppercase}.summary-value{font-size:17px;font-weight:650;margin:5px 0 0}.summary-sub{font-size:9px;color:#7a7a71;margin:3px 0 0}
      .model-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:.7rem 0 1rem}.model-card{background:white;border:1px solid #e4e4dc;padding:10px 12px;border-radius:4px}.model-card.active{border-color:#9fb275;background:#fbfcf7}.model-name{font-size:10px;color:#55564e;margin:0 0 4px}.model-score{font:16px 'DM Mono',monospace;color:#6b8445;margin:0}.model-sub{font-size:8px;color:#96958c;margin:4px 0 0}
      .stForm{background:#fff;border:1px solid #e4e4dc;border-radius:5px;padding:1.15rem 1.3rem}.stForm label{font-size:11px}.stForm [data-testid="stMarkdownContainer"] h3{font-size:12px;letter-spacing:.04em;color:#526b2e!important;border-bottom:1px solid #ecece6;padding:0 0 8px;margin:.5rem 0 .8rem}.stForm hr{margin:.7rem 0}
      /* Keep Streamlit input labels and help text legible on its light form surface. */
      label[data-testid="stWidgetLabel"],label[data-testid="stWidgetLabel"] *,
      [data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] *,
      .stApp label,.stApp label p,[data-testid="stCaptionContainer"],.stCaption{color:#292a24!important;opacity:1!important}
      [data-baseweb="select"]>div{background:#fff!important;border-color:#c9c9c0!important}
      [data-baseweb="select"] *,[data-testid="stNumberInput"] input{color:#292a24!important;-webkit-text-fill-color:#292a24!important;opacity:1!important}
      [role="listbox"],[role="option"]{color:#292a24!important;background:#fff!important}
      [data-testid="stNumberInput"] button{color:#34352e!important}
      h1,h2,h3,h4,[data-testid="stMarkdownContainer"] h1,[data-testid="stMarkdownContainer"] h2,[data-testid="stMarkdownContainer"] h3{color:#292a24!important;opacity:1!important}
      .stForm [data-testid="stMarkdownContainer"] h3{color:#526b2e!important}
      .kicker,.summary-label,.model-name{opacity:1!important}
      [data-testid="stFormSubmitButton"] button{background:#292a24;color:white;border:0;min-height:44px;font-weight:600}[data-testid="stFormSubmitButton"] button:hover{background:#41443a;color:white}
      div[data-testid="stMetric"]{background:#fff;border:1px solid #e4e4dc;padding:12px;border-radius:4px}.result-banner{padding:13px 16px;border-radius:4px;font-size:14px;font-weight:650;margin:.55rem 0 1rem}.risk{background:#fbf4e9;border:1px solid #ead8bc;color:#835b30}.clear{background:#f1f6e9;border:1px solid #dce6ca;color:#526b32}
      .reason-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.reason-card{background:#fff;border:1px solid #e4e4dc;border-radius:4px;padding:13px 15px;min-height:110px}.reason-top{display:flex;justify-content:space-between;gap:8px}.reason-title{font-size:11px;font-weight:650;margin:0;color:#383930}.reason-delta{font:8px 'DM Mono',monospace;color:#6c8543;white-space:nowrap}.reason-values{font-size:9px;color:#77776d;margin:6px 0}.reason-copy{font-size:9px;line-height:1.6;color:#77776d;margin:0}.fine{font-size:10px;line-height:1.7;color:#77776d}hr{border-color:#e4e4dc}
      @media(max-width:700px){.block-container{padding:1rem 1rem 2rem}.summary{grid-template-columns:1fr 1fr}.summary-card:first-child{grid-column:1/-1}.model-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.reason-grid{grid-template-columns:1fr}.hero{padding-top:1.2rem}}
    </style>''',unsafe_allow_html=True)
    st.markdown('<div style="display:flex;justify-content:space-between;align-items:center"><div class="brand">car<span>.</span>ly</div><div class="kicker">CLAIM EXPLORER · RESEARCH DEMO</div></div>',unsafe_allow_html=True)
    st.divider()
    st.markdown('<section class="hero"><div class="kicker">MACHINE LEARNING · VEHICLE INSURANCE</div><h1>Every claim has a <em>story.</em></h1><p class="lead">Enter claim details to see a classifier prediction and inspect which individual inputs shift the model score.</p></section>',unsafe_allow_html=True)
    try:
        models,report,training_features,training_labels=load_models()
    except Exception as exc:
        st.error(f"Could not train the project models: {exc}")
        st.info("Install requirements.txt and confirm that the project dataset is present.")
        st.stop()

    selected_model=report["best_model"]
    accuracy=report["accuracy"][selected_model]
    st.markdown(f'<div class="summary"><div class="summary-card"><div class="summary-label">Selected automatically · highest accuracy</div><div class="summary-value">{selected_model}</div><p class="summary-sub">Top score among the seven trained models.</p></div><div class="summary-card"><div class="summary-label">Held-out accuracy</div><div class="summary-value">{accuracy:.2f}%</div><p class="summary-sub">This training run · notebook test split</p></div><div class="summary-card"><div class="summary-label">Source claims</div><div class="summary-value">{report["records"]:,}</div><p class="summary-sub">{report["fraud_records"]:,} fraud-labeled records</p></div></div>',unsafe_allow_html=True)

    st.markdown('### Claim details')
    st.markdown('<p class="fine">Complete each section, then run the selected classifier. Fields follow the project notebook and dataset.</p>',unsafe_allow_html=True)
    months=list(MONTHS)
    days=["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
    makes=list(MAPS["Make"])
    with st.form("claim_prediction_form"):
        st.markdown("### 01 · Accident & timing")
        c=st.columns(3)
        month=c[0].selectbox("Accident month",months)
        week=c[1].selectbox("Accident week of month",[1,2,3,4,5])
        day=c[2].selectbox("Accident weekday",days)
        c=st.columns(3)
        area=c[0].selectbox("Accident area",["Urban","Rural"])
        fault=c[1].selectbox("Fault assigned to",["Policy Holder","Third Party"])
        police=c[2].selectbox("Police report filed",["Yes","No"])

        st.markdown("### 02 · Claim details")
        c=st.columns(3)
        claim_month=c[0].selectbox("Claim filed month",months)
        claim_week=c[1].selectbox("Claim filed week",[1,2,3,4,5])
        claim_day=c[2].selectbox("Claim filed weekday",days)
        c=st.columns(3)
        days_accident=c[0].selectbox("Days: policy to accident",list(MAPS["Days_Policy_Accident"]))
        days_claim=c[1].selectbox("Days: policy to claim",list(MAPS["Days_Policy_Claim"]))
        rating=c[2].selectbox("Driver rating",[1,2,3,4])

        st.markdown("### 03 · Driver & policy")
        c=st.columns(3)
        age=c[0].number_input("Driver age",min_value=16,max_value=100,value=38)
        holder_age=c[1].selectbox("Policyholder age band",list(MAPS["AgeOfPolicyHolder"]))
        sex=c[2].selectbox("Driver sex",["Male","Female"])
        c=st.columns(3)
        marital=c[0].selectbox("Marital status",list(MAPS["MaritalStatus"]))
        category=c[1].selectbox("Vehicle category",list(MAPS["VehicleCategory"]))
        base_policy=c[2].selectbox("Base policy",list(MAPS["BasePolicy"]))
        c=st.columns(3)
        policy_type=c[0].selectbox("Combined policy type",[f"{cat} - {base}" for cat in MAPS["VehicleCategory"] for base in MAPS["BasePolicy"]])
        agent=c[1].selectbox("Agent type",["External","Internal"])
        past_claims=c[2].selectbox("Past claims",list(MAPS["PastNumberOfClaims"]))

        st.markdown("### 04 · Vehicle & incident")
        c=st.columns(3)
        make=c[0].selectbox("Vehicle make",makes)
        vehicle_age=c[1].selectbox("Vehicle age",list(MAPS["AgeOfVehicle"]))
        vehicle_price=c[2].selectbox("Vehicle value band",list(MAPS["VehiclePrice"]))
        c=st.columns(3)
        deductible=c[0].selectbox("Deductible ($)",[300,400,500,700])
        witness=c[1].selectbox("Witness present",["Yes","No"])
        supplements=c[2].selectbox("Supplementary reports",list(MAPS["NumberOfSuppliments"]))
        c=st.columns(3)
        address_change=c[0].selectbox("Address change before claim",list(MAPS["AddressChange_Claim"]))
        cars=c[1].selectbox("Cars on policy",list(MAPS["NumberOfCars"]))
        representative=c[2].number_input("Policy representative number",min_value=1,max_value=16,value=8)
        c=st.columns(3)
        year=c[0].selectbox("Accident year",[1994,1995,1996],index=1)
        submitted=st.form_submit_button("Predict this claim",use_container_width=True)

    if submitted:
        payload={"Month":month,"WeekOfMonth":week,"DayOfWeek":day,"AccidentArea":area,"Fault":fault,"PoliceReportFiled":police,"MonthClaimed":claim_month,"WeekOfMonthClaimed":claim_week,"DayOfWeekClaimed":claim_day,"Days_Policy_Accident":days_accident,"Days_Policy_Claim":days_claim,"DriverRating":rating,"Age":age,"AgeOfPolicyHolder":holder_age,"Sex":sex,"MaritalStatus":marital,"VehicleCategory":category,"BasePolicy":base_policy,"PolicyType":policy_type,"AgentType":agent,"PastNumberOfClaims":past_claims,"Make":make,"AgeOfVehicle":vehicle_age,"VehiclePrice":vehicle_price,"Deductible":deductible,"WitnessPresent":witness,"NumberOfSuppliments":supplements,"AddressChange_Claim":address_change,"NumberOfCars":cars,"RepNumber":representative,"Year":year}
        try:
            claim=prepare_claim(payload)
            model=models[selected_model]
            predicted=int(model.predict(claim)[0])
            value,score_label=model_score(model,claim)
            shap_result=shap_explanation(model,claim,training_features)
            st.session_state["prediction_result"]={"model":selected_model,"predicted":predicted,"score":value,"score_label":score_label,"shap":shap_result}
        except Exception as exc:
            st.error(f"Could not make this prediction: {exc}")

    result=st.session_state.get("prediction_result")
    if result and result["model"]==selected_model:
        st.divider()
        st.markdown('<div class="kicker">PREDICTION RESULT</div>',unsafe_allow_html=True)
        verdict="Flagged for review · fraud-labeled class predicted" if result["predicted"] else "No fraud flag predicted · non-fraud class predicted"
        flavor="risk" if result["predicted"] else "clear"
        st.markdown(f'<div class="result-banner {flavor}">{verdict}</div>',unsafe_allow_html=True)
        c=st.columns(3)
        c[0].metric(result["score_label"],f"{result['score']*100:.1f}%")
        c[1].metric("Selected model",result["model"])
        c[2].metric("Held-out accuracy",f"{report['accuracy'][selected_model]:.2f}%")
        st.markdown("### Why did the model predict this? · SHAP")
        st.markdown(f'<p class="fine">SHAP starts from a baseline fraud-class score of <strong>{result["shap"]["baseline_display"]}</strong>, then attributes shifts to individual fields. Positive contributions move toward the fraud-labeled class; negative contributions move away.</p>',unsafe_allow_html=True)
        if result["shap"]["features"]:
            cards=[]
            for reason in result["shap"]["features"]:
                direction="↑ toward fraud" if reason["direction"]=="increased" else "↓ away from fraud"
                cards.append(f'<div class="reason-card"><div class="reason-top"><p class="reason-title">{reason["label"]}</p><span class="reason-delta">{direction} · {reason["display_impact"]}</span></div><p class="reason-values">This claim: <strong>{reason["value"]}</strong></p><p class="reason-copy">This field {reason["explanation"]}.</p></div>')
            st.markdown('<div class="reason-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)
        else:
            st.info("SHAP found no meaningful individual feature contributions for this prediction.")
        st.caption(f'Explanation method: {result["shap"]["method"]}. SHAP explains the model behavior; it does not establish a real-world cause.')

    st.divider()


render_app()


