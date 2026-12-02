"""SHAP-based explanations for the saved churn model."""

from pathlib import Path
from typing import Dict, Iterable, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

try:
    from .data_prep import clean_churn_data, load_churn_data
except ImportError:
    from data_prep import clean_churn_data, load_churn_data


def load_model(model_path: Path) -> object:
    """Load a serialized scikit-learn pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    return joblib.load(model_path)


def transform_features(pipeline: object, X: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    """Transform customers and return feature values and meaningful names."""
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except AttributeError:
        feature_names = [f"feature_{index}" for index in range(transformed.shape[1])]

    feature_names = [name.split("__", 1)[-1] for name in feature_names]
    return transformed, feature_names


def get_shap_values(explainer: object, transformed: np.ndarray) -> np.ndarray:
    """Normalize SHAP output across supported shap and estimator versions."""
    result = explainer(transformed)

    if hasattr(result, "values"):
        values = np.asarray(result.values)
    else:
        values = np.asarray(result)

    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        else:
            values = values[:, 1, :]

    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP values shape: {values.shape}")
    return values


def make_shap_explanation(
    pipeline: object,
    X: pd.DataFrame,
    reports_dir: Path,
) -> Tuple[np.ndarray, list[str], np.ndarray]:
    """Create a top-10 SHAP summary plot and return explanation data."""
    transformed, feature_names = transform_features(pipeline, X)
    model = pipeline.named_steps["model"]

    model_class = model.__class__.__name__.lower()
    if any(name in model_class for name in ("forest", "gradient", "boost", "tree")):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, transformed)

    values = get_shap_values(explainer, transformed)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(values, transformed, feature_names=feature_names, max_display=10, show=False)
    plt.title("Top 10 Churn Drivers")
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    return values, feature_names, transformed


def explain_customer(
    pipeline: object,
    customer: pd.DataFrame,
    reports_dir: Path,
    customer_label: str = "customer",
) -> Dict[str, object]:
    """Explain one customer's predicted churn probability in plain terms.

    Args:
        pipeline: Fitted preprocessing and classification pipeline.
        customer: One-row DataFrame containing model input features.
        reports_dir: Directory in which to save an optional waterfall plot.
        customer_label: Label used in plot filenames and result text.

    Returns:
        A dictionary containing the churn probability, prediction, and the
        five features that pushed the prediction most strongly in each direction.
    """
    if len(customer) != 1:
        raise ValueError("customer must contain exactly one row")

    transformed, feature_names = transform_features(pipeline, customer)
    model = pipeline.named_steps["model"]
    model_class = model.__class__.__name__.lower()

    if any(name in model_class for name in ("forest", "gradient", "boost", "tree")):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, transformed)

    values = get_shap_values(explainer, transformed)[0]
    probability = float(pipeline.predict_proba(customer)[0, 1])

    ranked = sorted(
        zip(feature_names, values), key=lambda item: abs(item[1]), reverse=True
    )
    increasing = [(name, float(value)) for name, value in ranked if value > 0][:5]
    decreasing = [(name, float(value)) for name, value in ranked if value < 0][:5]

    print(f"{customer_label}: churn probability = {probability:.1%}")
    print("Factors increasing predicted churn:", increasing)
    print("Factors decreasing predicted churn:", decreasing)

    try:
        base_value = explainer.expected_value
        if isinstance(base_value, Iterable) and not isinstance(base_value, (str, bytes)):
            base_value = np.asarray(base_value).reshape(-1)[-1]

        explanation = shap.Explanation(
            values=values,
            base_values=float(base_value),
            data=transformed[0],
            feature_names=feature_names,
        )
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=10, show=False)
        plt.tight_layout()
        safe_label = "".join(char if char.isalnum() or char in "-_" else "_" for char in customer_label)
        plt.savefig(reports_dir / f"shap_{safe_label}.png", dpi=150, bbox_inches="tight")
        plt.close()
    except (AttributeError, TypeError, ValueError):
        pass

    return {
        "churn_probability": probability,
        "prediction": "Churn" if probability >= 0.5 else "No churn",
        "increasing_churn": increasing,
        "decreasing_churn": decreasing,
    }


def plain_feature_name(feature_name: str) -> str:
    """Convert an encoded feature name into a readable phrase."""
    replacements = {
        "Contract_Month-to-month": "month-to-month contracts",
        "Contract_One year": "one-year contracts",
        "Contract_Two year": "two-year contracts",
        "tenure": "short tenure",
        "MonthlyCharges": "high monthly charges",
        "TotalCharges": "total charges",
        "PaymentMethod_Electronic check": "electronic-check payment",
        "InternetService_Fiber optic": "fiber-optic internet",
    }
    return replacements.get(feature_name, feature_name.replace("_", " ").lower())


def write_insights_markdown(
    feature_names: list[str],
    values: np.ndarray,
    reports_dir: Path,
) -> None:
    """Write a plain-English summary of the five strongest average SHAP drivers."""
    mean_importance = np.mean(np.abs(values), axis=0)
    top_indices = np.argsort(mean_importance)[::-1][:5]

    lines = [
        "# Top Churn Drivers",
        "",
        "SHAP ranks the following features as the five strongest overall drivers of predicted churn:",
        "",
    ]

    for rank, index in enumerate(top_indices, start=1):
        feature_name = feature_names[index]
        plain_name = plain_feature_name(feature_name)
        lines.append(
            f"{rank}. **{plain_name.capitalize()}** — this feature has substantial influence on the model's churn score; a higher SHAP effect pushes the prediction toward churn, while a lower or negative effect pushes it toward retention."
        )

    lines.extend(
        [
            "",
            "These are model associations, not guaranteed causes. They can help customer teams prioritize retention outreach and investigate these patterns further.",
        ]
    )

    (reports_dir / "insights.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> Dict[str, object]:
    """Load the final model, generate SHAP plots, and explain the first customer."""
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "churn_model.joblib"
    data_path = project_root / "data" / "churn.csv"
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    pipeline = load_model(model_path)
    raw_df = load_churn_data(data_path)
    X, _ = clean_churn_data(raw_df)

    values, feature_names, _ = make_shap_explanation(pipeline, X, reports_dir)
    write_insights_markdown(feature_names, values, reports_dir)

    first_customer = X.iloc[[0]]
    explanation = explain_customer(
        pipeline,
        first_customer,
        reports_dir,
        customer_label="First customer",
    )

    print(f"Saved SHAP summary to: {reports_dir / 'shap_summary.png'}")
    print(f"Saved insights to: {reports_dir / 'insights.md'}")
    return explanation


if __name__ == "__main__":
    main()
