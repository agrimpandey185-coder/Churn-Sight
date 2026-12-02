"""Tests for ChurnSight data cleaning utilities."""

import pandas as pd
import pytest

from src.data_prep import clean_churn_data


def make_raw_customer() -> pd.DataFrame:
    """Create a minimal raw Telco customer row for cleaning tests."""
    return pd.DataFrame(
        {
            "customerID": ["0001-TEST"],
            "TotalCharges": ["  125.50  "],
            "MonthlyCharges": [70.25],
            "tenure": [2],
            "Contract": ["Month-to-month"],
            "Churn": ["Yes"],
        }
    )


def test_clean_churn_data_converts_charges_and_drops_id() -> None:
    """Cleaning converts charges, removes customerID, and separates the target."""
    X, y = clean_churn_data(make_raw_customer())

    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert pd.api.types.is_numeric_dtype(X["TotalCharges"])
    assert X.loc[0, "TotalCharges"] == 125.50
    assert y.tolist() == [1]


def test_clean_churn_data_handles_blank_total_charges() -> None:
    """Blank TotalCharges values become missing numeric values."""
    raw = make_raw_customer()
    raw.loc[0, "TotalCharges"] = "   "

    X, y = clean_churn_data(raw)

    assert pd.isna(X.loc[0, "TotalCharges"])
    assert y.tolist() == [0]


def test_clean_churn_data_maps_both_churn_classes() -> None:
    """Both supported target values map to binary integers."""
    raw = pd.concat(
        [make_raw_customer(), make_raw_customer().assign(Churn="No")],
        ignore_index=True,
    )

    _, y = clean_churn_data(raw)

    assert y.tolist() == [1, 0]


def test_clean_churn_data_rejects_unexpected_churn_values() -> None:
    """Unexpected target values raise a clear validation error."""
    raw = make_raw_customer().assign(Churn="Maybe")

    with pytest.raises(ValueError, match="unexpected value"):
        clean_churn_data(raw)
