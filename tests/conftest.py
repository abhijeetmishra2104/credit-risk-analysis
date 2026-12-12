"""Shared fixtures: repository paths and training-data statistics."""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Loan_default.csv"
SCHEMA_PATH = ROOT / "artifacts" / "feature_schema.json"
APP_PATH = ROOT / "app.py"
TARGET = "Default"


@pytest.fixture(scope="session")
def training_df() -> pd.DataFrame:
    """Training data without the identifier column."""
    return pd.read_csv(DATA_PATH).drop(columns=["LoanID"])


@pytest.fixture(scope="session")
def training_ranges(training_df) -> dict[str, tuple[float, float]]:
    """Min and max of every numeric feature in the training data."""
    num = training_df.drop(columns=[TARGET]).select_dtypes("number")
    return {c: (num[c].min(), num[c].max()) for c in num.columns}
