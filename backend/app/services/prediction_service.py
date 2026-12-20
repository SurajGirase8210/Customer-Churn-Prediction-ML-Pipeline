
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "models" / "customer_churn_pipeline.pkl"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"
BACKGROUND_PATH = PROJECT_ROOT / "models" / "shap_background.pkl"


model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

THRESHOLD = float(config["threshold"])

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

CLASSES = list(classifier.classes_)
POSITIVE_CLASS_INDEX = CLASSES.index("Yes")

FEATURE_NAMES = list(preprocessor.get_feature_names_out())

shap_background = joblib.load(BACKGROUND_PATH)

# Create the explainer once when the application starts
explainer = shap.LinearExplainer(
    classifier,
    shap_background
)


def transform_customer(customer_data: dict) -> pd.DataFrame:
    customer_df = pd.DataFrame([customer_data])

    transformed = preprocessor.transform(customer_df)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return pd.DataFrame(
        transformed,
        columns=FEATURE_NAMES
    )


def predict_customer(customer_data: dict) -> dict:
    customer_df = pd.DataFrame([customer_data])

    probabilities = model.predict_proba(customer_df)

    churn_probability = float(
        probabilities[0, POSITIVE_CLASS_INDEX]
    )

    prediction = (
        "Yes" if churn_probability >= THRESHOLD else "No"
    )

    return {
        "churn_prediction": prediction,
        "churn_probability": round(churn_probability, 6),
        "decision_threshold": THRESHOLD
    }


def explain_customer(customer_data: dict) -> dict:
    transformed_customer = transform_customer(customer_data)

    explanation = explainer(transformed_customer)

    contributions = explanation.values[0]

    importance = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "shap_value": contributions
    })

    importance["absolute_value"] = importance[
        "shap_value"
    ].abs()

    importance = importance.sort_values(
        "absolute_value",
        ascending=False
    )

    top_features = []

    for _, row in importance.head(10).iterrows():
        value = float(row["shap_value"])

        top_features.append({
            "feature": row["feature"],
            "shap_value": round(value, 6),
            "impact": (
                "increases churn output"
                if value > 0
                else "decreases churn output"
            )
        })

    prediction = predict_customer(customer_data)

    return {
        **prediction,
        "explanation_output": "log_odds",
        "baseline_value": float(explanation.base_values[0]),
        "top_features": top_features
    }
