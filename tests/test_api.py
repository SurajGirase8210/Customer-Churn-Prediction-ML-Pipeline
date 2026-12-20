
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def sample_customer():
    """Return a valid customer profile for API testing."""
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


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() is not None


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() is not None


def test_predict_endpoint():
    response = client.post(
        "/predict",
        json=sample_customer(),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["churn_prediction"] in ["Yes", "No"]
    assert 0 <= result["churn_probability"] <= 1
    assert result["decision_threshold"] == 0.35



def test_explain_endpoint():
    response = client.post(
        "/explain",
        json=sample_customer(),
    )

    assert response.status_code == 200

    result = response.json()

    # Verify prediction information
    assert result["churn_prediction"] in ["Yes", "No"]
    assert 0 <= result["churn_probability"] <= 1
    assert result["decision_threshold"] == 0.35

    # Verify SHAP explanation
    assert result["explanation_output"] == "log_odds"
    assert "baseline_value" in result
    assert isinstance(result["baseline_value"], (int, float))

    # Verify top feature contributions
    assert "top_features" in result
    assert len(result["top_features"]) > 0

    for feature in result["top_features"]:
        assert "feature" in feature
        assert "shap_value" in feature
        assert "impact" in feature



def test_predict_rejects_invalid_customer():
    response = client.post(
        "/predict",
        json={"gender": "Male"},
    )

    assert response.status_code == 422
