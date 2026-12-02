"""FastAPI application for ChurnSight customer churn predictions."""

from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"


class CustomerFeatures(BaseModel):
    """Customer attributes used by the churn prediction model."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120, description="Customer tenure in months")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No phone service", "No", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["No", "Yes", "No internet service"]
    StreamingMovies: Literal["No", "Yes", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0, description="Current monthly bill")
    TotalCharges: float = Field(..., ge=0, description="Total charges accumulated")

    class Config:
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Churn prediction response."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: Literal["Churn", "No churn"]
    risk_level: Literal["Low", "Medium", "High"]


app = FastAPI(
    title="ChurnSight API",
    description="Predicts whether a telecom customer is likely to churn.",
    version="1.0.0",
)

_model: Optional[object] = None


def load_model() -> object:
    """Load the serialized prediction pipeline once for API reuse."""
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model is not available. Train the model before starting the API.",
            )
        try:
            _model = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="The saved model could not be loaded.",
            ) from exc

    return _model


def get_risk_level(probability: float) -> Literal["Low", "Medium", "High"]:
    """Map a churn probability to a simple operational risk level."""
    if probability < 0.30:
        return "Low"
    if probability < 0.70:
        return "Medium"
    return "High"


@app.get("/health", tags=["System"])
def health() -> dict[str, object]:
    """Report API availability and whether the trained model is accessible."""
    model_available = MODEL_PATH.exists()
    status = "ready" if model_available else "degraded"

    return {
        "status": status,
        "model_available": model_available,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn for one telecom customer."""
    model = load_model()

    try:
        payload = customer.model_dump() if hasattr(customer, "model_dump") else customer.dict()
        customer_frame = pd.DataFrame([payload])
        probability = float(model.predict_proba(customer_frame)[0, 1])
    except KeyError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The model received an unexpected or missing feature: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed because the customer data was incompatible with the model.",
        ) from exc

    probability = min(max(probability, 0.0), 1.0)
    label: Literal["Churn", "No churn"] = "Churn" if probability >= 0.5 else "No churn"

    return PredictionResponse(
        churn_probability=probability,
        prediction=label,
        risk_level=get_risk_level(probability),
    )
