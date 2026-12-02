"""Streamlit dashboard for ChurnSight churn predictions."""

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"


st.set_page_config(
    page_title="ChurnSight",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model() -> object:
    """Load and cache the serialized model pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python src/train.py` first."
        )
    return joblib.load(MODEL_PATH)


def risk_style(probability: float) -> Tuple[str, str]:
    """Return risk label and display color for a churn probability."""
    if probability < 0.30:
        return "Low", "green"
    if probability < 0.70:
        return "Medium", "orange"
    return "High", "red"


def customer_form() -> Optional[pd.DataFrame]:
    """Render the sidebar customer form and return submitted feature data."""
    st.sidebar.header("Customer details")

    gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.sidebar.selectbox("Senior citizen", [0, 1])
    partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])

    tenure = st.sidebar.slider("Tenure (months)", 0, 120, 12)
    phone_service = st.sidebar.selectbox("Phone service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox(
        "Multiple lines", ["No", "Yes", "No phone service"]
    )

    internet_service = st.sidebar.selectbox(
        "Internet service", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.sidebar.selectbox(
        "Online security", ["No", "Yes", "No internet service"]
    )
    online_backup = st.sidebar.selectbox(
        "Online backup", ["No", "Yes", "No internet service"]
    )
    device_protection = st.sidebar.selectbox(
        "Device protection", ["No", "Yes", "No internet service"]
    )
    tech_support = st.sidebar.selectbox(
        "Tech support", ["No", "Yes", "No internet service"]
    )
    streaming_tv = st.sidebar.selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    streaming_movies = st.sidebar.selectbox(
        "Streaming movies", ["No", "Yes", "No internet service"]
    )

    contract = st.sidebar.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.sidebar.selectbox("Paperless billing", ["Yes", "No"])
    payment_method = st.sidebar.selectbox(
        "Payment method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    monthly_charges = st.sidebar.number_input(
        "Monthly charges", min_value=0.0, max_value=500.0, value=85.50, step=0.50
    )
    total_charges = st.sidebar.number_input(
        "Total charges", min_value=0.0, max_value=200000.0, value=1020.25, step=10.0
    )

    if not st.sidebar.button("Predict", type="primary", use_container_width=True):
        return None

    return pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )


def render_gauge(probability: float) -> None:
    """Render a gauge-like progress bar and colour-coded risk label."""
    risk_label, colour = risk_style(probability)

    st.subheader("Churn risk")
    gauge_columns = st.columns([1, 3])
    gauge_columns[0].markdown(
        f"<div style='font-size:2.2rem;font-weight:700;color:{colour};'>"
        f"{probability:.1%}</div>",
        unsafe_allow_html=True,
    )
    gauge_columns[0].markdown(f"**{risk_label} risk**")
    gauge_columns[1].progress(probability)


def render_prediction(model: object, customer: pd.DataFrame) -> None:
    """Generate and display a prediction for submitted customer details."""
    try:
        probability = float(model.predict_proba(customer)[0, 1])
    except Exception as exc:
        st.error("The customer details could not be processed by the saved model.")
        st.exception(exc)
        return

    probability = min(max(probability, 0.0), 1.0)
    render_gauge(probability)

    prediction = "Likely to churn" if probability >= 0.5 else "Likely to stay"
    st.success(prediction)


def render_performance_tab() -> None:
    """Show confusion-matrix and ROC-curve report images."""
    confusion_path = REPORTS_DIR / "confusion_matrix.png"
    roc_path = REPORTS_DIR / "roc_curve.png"

    columns = st.columns(2)
    if confusion_path.exists():
        columns[0].image(str(confusion_path), caption="Confusion matrix", use_container_width=True)
    else:
        columns[0].info("Run model training to generate `reports/confusion_matrix.png`.")

    if roc_path.exists():
        columns[1].image(str(roc_path), caption="ROC curve", use_container_width=True)
    else:
        columns[1].info("Run model training to generate `reports/roc_curve.png`.")


def render_shap_tab() -> None:
    """Show SHAP feature importance and the short written insights."""
    shap_path = REPORTS_DIR / "shap_summary.png"
    insights_path = REPORTS_DIR / "insights.md"

    if shap_path.exists():
        st.image(str(shap_path), caption="SHAP feature importance", use_container_width=True)
    else:
        st.info("Run `python src/explain.py` to generate `reports/shap_summary.png`.")

    if insights_path.exists():
        st.markdown(insights_path.read_text(encoding="utf-8"))


def render_about_tab() -> None:
    """Explain the purpose and intended use of ChurnSight."""
    st.markdown(
        """
        ## About ChurnSight

        ChurnSight is an end-to-end machine learning project for predicting whether
        telecom customers are likely to cancel their service.

        ### Workflow

        1. Raw customer data is cleaned and prepared for modeling.
        2. Logistic Regression, Random Forest, and Gradient Boosting are compared.
        3. The strongest model is tuned and saved as a reusable pipeline.
        4. SHAP explanations identify patterns associated with churn.
        5. This dashboard provides direct, local predictions without relying on the API.

        ### Using the predictions

        The displayed probability is a model estimate, not a guaranteed outcome.
        Use it to prioritize retention conversations and further customer analysis.

        ### Risk levels

        - **Low:** probability below 30%
        - **Medium:** probability from 30% to below 70%
        - **High:** probability of 70% or more

        """
    )


def main() -> None:
    """Run the ChurnSight dashboard."""
    st.title("📊 ChurnSight")
    st.caption("Telecom customer churn prediction and model insights")

    customer = customer_form()

    prediction_tab, performance_tab, shap_tab, about_tab = st.tabs(
        ["Prediction", "Model performance", "SHAP", "About"]
    )

    with prediction_tab:
        try:
            model = load_model()
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()

        if customer is not None:
            render_prediction(model, customer)
        else:
            st.info("Complete the customer details in the sidebar, then select **Predict**.")

    with performance_tab:
        render_performance_tab()

    with shap_tab:
        render_shap_tab()

    with about_tab:
        render_about_tab()


if __name__ == "__main__":
    main()
