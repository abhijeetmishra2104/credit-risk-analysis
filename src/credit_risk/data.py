"""Load Loan_default.csv and split it into train, validation and test sets.

Every model choice (features, hyperparameters, calibration, threshold) is made
on train or validation data. The test split is scored once, at the end.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "Loan_default.csv"

TARGET = "Default"
ID_COLUMN = "LoanID"
SEED = 42
SPLIT_FRACTIONS = {"train": 0.6, "valid": 0.2, "test": 0.2}

NUMERIC = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
]
CATEGORICAL = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
]
COLUMNS = [ID_COLUMN, *NUMERIC, *CATEGORICAL, TARGET]


class Splits(NamedTuple):
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check it has exactly the expected columns."""
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(COLUMNS)
    if missing or extra:
        raise ValueError(f"unexpected columns: missing={sorted(missing)} extra={sorted(extra)}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must be 0/1")
    return df


def split_data(
    df: pd.DataFrame, seed: int = SEED, fractions: dict[str, float] = SPLIT_FRACTIONS
) -> Splits:
    """Stratified train/valid/test split on the target (60/20/20 by default)."""
    if abs(sum(fractions[k] for k in ("train", "valid", "test")) - 1) > 1e-9:
        raise ValueError(f"split fractions must sum to 1: {fractions}")
    rest, test = train_test_split(
        df, test_size=fractions["test"], stratify=df[TARGET], random_state=seed
    )
    valid_share = fractions["valid"] / (1 - fractions["test"])
    train, valid = train_test_split(
        rest, test_size=valid_share, stratify=rest[TARGET], random_state=seed
    )
    return Splits(train, valid, test)


def xy(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Feature frame (in the given column order) and target."""
    return df[features], df[TARGET]
