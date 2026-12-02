"""Train and evaluate customer churn classification models."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

try:
    from .data_prep import build_preprocessor, clean_churn_data, load_churn_data, split_data
except ImportError:
    from data_prep import build_preprocessor, clean_churn_data, load_churn_data, split_data


RANDOM_STATE = 42
CV_FOLDS = 5


def build_models() -> Dict[str, Any]:
    """Create the candidate classifiers.

    ``class_weight="balanced"`` is used for Logistic Regression and Random
    Forest because churn is the minority class. This adjusts the training loss
    without duplicating rows, making it lighter and less intrusive than SMOTE.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: Any,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Compare candidate models using stratified five-fold cross-validation."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    pipelines: Dict[str, Pipeline] = {}

    for name, classifier in build_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", classifier)]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        rows.append(
            {
                "Model": name,
                "Accuracy": scores["test_accuracy"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
                "F1": scores["test_f1"].mean(),
                "ROC-AUC": scores["test_roc_auc"].mean(),
            }
        )
        pipelines[name] = pipeline

    comparison = pd.DataFrame(rows).set_index("Model").sort_values("ROC-AUC", ascending=False)
    print("\nCross-validation comparison (5-fold):")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    return comparison, pipelines


def get_grid_parameters(model_name: str) -> Dict[str, list[Any]]:
    """Return a compact tuning grid for the selected model."""
    if model_name == "Logistic Regression":
        return {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        }
    if model_name == "Random Forest":
        return {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2],
        }
    return {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3],
    }


def evaluate_final_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reports_dir: Path,
) -> Dict[str, float]:
    """Evaluate the tuned pipeline and save confusion-matrix and ROC plots."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["No churn", "Churn"]).plot(
        cmap="Blues", values_format="d", ax=ax
    )
    ax.set_title("Churn Model Confusion Matrix")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(false_positive_rate, true_positive_rate, label=f"Model (AUC = {metrics['ROC-AUC']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nTest-set evaluation:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return metrics


def main() -> Pipeline:
    """Run training, tuning, evaluation, plotting, and model serialization."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "churn.csv"
    reports_dir = project_root / "reports"
    models_dir = project_root / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_churn_data(data_path)
    X, y = clean_churn_data(raw_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessor(X_train)
    comparison, pipelines = compare_models(X_train, y_train, preprocessor)

    best_name = comparison.index[0]
    print(f"\nBest model by cross-validated ROC-AUC: {best_name}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=pipelines[best_name],
        param_grid=get_grid_parameters(best_name),
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)

    print(f"Best GridSearchCV ROC-AUC: {grid.best_score_:.4f}")
    print("Best parameters:", grid.best_params_)

    evaluate_final_model(grid.best_estimator_, X_test, y_test, reports_dir)

    model_path = models_dir / "churn_model.joblib"
    joblib.dump(grid.best_estimator_, model_path)
    print(f"\nSaved final pipeline to: {model_path}")
    return grid.best_estimator_


if __name__ == "__main__":
    main()
