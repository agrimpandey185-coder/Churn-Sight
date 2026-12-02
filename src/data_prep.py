"""Data loading, cleaning, preprocessing, and splitting utilities."""

from pathlib import Path
from typing import Tuple, Union

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PathLike = Union[str, Path]


def load_churn_data(file_path: PathLike = "data/churn.csv") -> pd.DataFrame:
    """Load the Telco churn CSV into a pandas DataFrame.

    Args:
        file_path: Path to the CSV file. Relative paths are resolved from the
            project root.

    Returns:
        The loaded DataFrame.

    Raises:
        FileNotFoundError: If the CSV file cannot be found.
    """
    path = Path(file_path)
    if not path.is_absolute() and not path.exists():
        project_root = Path(__file__).resolve().parent.parent
        candidate = project_root / path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Churn dataset not found: {path}")

    return pd.read_csv(path)


def clean_churn_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Clean a Telco churn DataFrame and separate features from the target.

    Blank and whitespace-only values in ``TotalCharges`` are converted to
    missing values before numeric conversion. The customer identifier is
    removed, and ``Churn`` is mapped from ``Yes``/``No`` to 1/0.

    Args:
        df: Raw Telco customer churn data.

    Returns:
        A tuple containing the feature DataFrame and binary churn target.

    Raises:
        KeyError: If required ``TotalCharges`` or ``Churn`` columns are missing.
    """
    if "TotalCharges" not in df.columns:
        raise KeyError("Missing required column: TotalCharges")
    if "Churn" not in df.columns:
        raise KeyError("Missing required column: Churn")

    cleaned = df.copy()
    cleaned["TotalCharges"] = cleaned["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True)
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns="customerID")

    cleaned["Churn"] = cleaned["Churn"].map({"Yes": 1, "No": 0})
    if cleaned["Churn"].isna().any():
        invalid = cleaned.loc[cleaned["Churn"].isna(), "Churn"].size
        raise ValueError(f"Found {invalid} unexpected value(s) in Churn; expected Yes or No")

    y = cleaned.pop("Churn").astype("int64")
    return cleaned, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing pipelines for categorical and numeric features.

    Numeric columns are median-imputed and standardized. Categorical columns
    are most-frequent-imputed and one-hot encoded, with unknown categories
    ignored when predictions are made.

    Args:
        X: Feature DataFrame used to identify categorical and numeric columns.

    Returns:
        A configured scikit-learn ``ColumnTransformer``.
    """
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into stratified train and test sets.

    Args:
        X: Feature DataFrame.
        y: Binary churn target.
        test_size: Fraction reserved for the test set.

    Returns:
        A tuple of ``X_train, X_test, y_train, y_test``.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=42,
    )
