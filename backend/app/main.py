
from fastapi import FastAPI
from typing import List

from backend.app.schemas import (
    CustomerInput,
    PredictionResponse
)

from backend.app.services.prediction_service import (
    predict_customer
)

from backend.app.schemas import (
    CustomerInput,
    PredictionResponse,
    ExplanationResponse
)

from backend.app.services.prediction_service import (
    predict_customer,
    explain_customer
)

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Machine Learning API for predicting "
        "telecom customer churn using Logistic Regression."
    ),
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "Logistic Regression",
        "threshold": 0.35
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(customer: CustomerInput):

    result = predict_customer(
        customer.model_dump()
    )

    return result


@app.post(
    "/explain",
    response_model=ExplanationResponse
)
def explain(customer: CustomerInput):

    return explain_customer(
        customer.model_dump()
    )



@app.post("/predict/batch")
def predict_batch(customers: List[CustomerInput]):

    if not customers:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one customer."
        )

    if len(customers) > 5000:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=400,
            detail="Maximum batch size is 5000 customers."
        )

    results = []

    for index, customer in enumerate(customers, start=1):

        customer_data = customer.model_dump()

        prediction = predict_customer(customer_data)

        probability = prediction["churn_probability"]

        if probability >= 0.70:
            risk_level = "High"
        elif probability >= 0.35:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        results.append({
            "customer_index": index,
            "churn_prediction": prediction["churn_prediction"],
            "churn_probability": probability,
            "decision_threshold": prediction["decision_threshold"],
            "risk_level": risk_level,
        })

    return {
        "total_customers": len(results),
        "predicted_churn": sum(
            item["churn_prediction"] == "Yes"
            for item in results
        ),
        "predicted_retained": sum(
            item["churn_prediction"] == "No"
            for item in results
        ),
        "results": results,
    }
