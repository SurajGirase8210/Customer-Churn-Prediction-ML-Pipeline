
from fastapi.testclient import TestClient

from backend.app.main import app

from unittest.mock import patch

client = TestClient(app)


def sample_customer():
    """Return a valid customer profile for batch testing."""
    return {
        "SeniorCitizen": 0,
        "tenure": 12,
        "MonthlyCharges": 70.00,
        "TotalCharges": 840.00,
        "gender": "Male",
        "Partner": "Yes",
        "Dependents": "Yes",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }


def test_batch_prediction_endpoint():
    customers = [
        sample_customer(),
        sample_customer(),
    ]

    response = client.post(
        "/predict/batch",
        json=customers,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_customers"] == 2
    assert result["predicted_churn"] + result["predicted_retained"] == 2
    assert len(result["results"]) == 2

    for index, customer_result in enumerate(result["results"], start=1):
        assert customer_result["customer_index"] == index
        assert customer_result["churn_prediction"] in ["Yes", "No"]
        assert 0 <= customer_result["churn_probability"] <= 1
        assert customer_result["decision_threshold"] == 0.35
        assert customer_result["risk_level"] in ["Low", "Medium", "High"]


def test_batch_prediction_rejects_empty_list():
    response = client.post(
        "/predict/batch",
        json=[],
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Please provide at least one customer."
    )


def test_batch_prediction_rejects_more_than_5000_customers():
    customers = [
        sample_customer()
        for _ in range(5001)
    ]

    response = client.post(
        "/predict/batch",
        json=customers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Maximum batch size is 5000 customers."
    )



def test_batch_prediction_assigns_high_risk():
    mocked_prediction = {
        "churn_prediction": "Yes",
        "churn_probability": 0.80,
        "decision_threshold": 0.35,
    }

    with patch(
        "backend.app.main.predict_customer",
        return_value=mocked_prediction,
    ):
        response = client.post(
            "/predict/batch",
            json=[sample_customer()],
        )

    assert response.status_code == 200
    assert response.json()["results"][0]["risk_level"] == "High"


def test_batch_prediction_assigns_low_risk():
    mocked_prediction = {
        "churn_prediction": "No",
        "churn_probability": 0.20,
        "decision_threshold": 0.35,
    }

    with patch(
        "backend.app.main.predict_customer",
        return_value=mocked_prediction,
    ):
        response = client.post(
            "/predict/batch",
            json=[sample_customer()],
        )

    assert response.status_code == 200
    assert response.json()["results"][0]["risk_level"] == "Low"
