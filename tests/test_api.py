"""Tests for the ChurnSight FastAPI endpoints."""

import numpy as np
from fastapi.testclient import TestClient

import api.main as api_main


VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1020.25,
}


class MockModel:
    """Small pipeline stand-in that returns predictable probabilities."""

    def predict_proba(self, customer_frame):
        return np.array([[0.22, 0.78]])


def test_predict_endpoint_returns_expected_response(monkeypatch) -> None:
    """A valid customer returns probability, label, and risk level."""
    monkeypatch.setattr(api_main, "load_model", lambda: MockModel())
    client = TestClient(api_main.app)

    response = client.post("/predict", json=VALID_CUSTOMER)

    assert response.status_code == 200
    body = response.json()
    assert body["churn_probability"] == 0.78
    assert body["prediction"] == "Churn"
    assert body["risk_level"] == "High"


def test_predict_endpoint_rejects_invalid_input() -> None:
    """Pydantic validation rejects missing fields and invalid enum values."""
    client = TestClient(api_main.app)
    invalid_customer = dict(VALID_CUSTOMER)
    invalid_customer.pop("tenure")
    invalid_customer["Contract"] = "Unsupported contract"

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422
    assert "detail" in response.json()


def test_predict_endpoint_rejects_negative_tenure() -> None:
    """Numeric input validation rejects negative tenure values."""
    client = TestClient(api_main.app)
    invalid_customer = dict(VALID_CUSTOMER)
    invalid_customer["tenure"] = -1

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422


def test_health_endpoint_reports_status() -> None:
    """The health endpoint remains available independently of model availability."""
    client = TestClient(api_main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()
    assert "model_available" in response.json()
