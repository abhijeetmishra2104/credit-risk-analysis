"""Preprocessors for the model pipelines, shared by the notebooks and training.

Every preprocessor takes a DataFrame with the raw feature columns:

- ``"woe"``: every feature replaced by the weight of evidence of its bin
  (``credit_risk.woe.WoEBinner``), the input of the WoE scorecard.
- ``"onehot_scaled"``: numerics standardised, categoricals one-hot encoded;
  for logistic regression on raw features.
- ``"onehot"``: numerics passed through unscaled, categoricals one-hot encoded;
  for XGBoost (trees need no scaling, and raw values keep SHAP readable).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data import NUMERIC
from credit_risk.woe import WoEBinner

PREPROCESSOR_KINDS = ("woe", "onehot_scaled", "onehot")


def split_features(features: list[str]) -> tuple[list[str], list[str]]:
    """(numeric, categorical) in the given order."""
    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f not in NUMERIC]
    return numeric, categorical


def build_preprocessor(features: list[str], kind: str, **params):
    """An unfitted preprocessor of the given kind for these features.

    ``params`` go to WoEBinner for ``kind="woe"``; the one-hot kinds take none.
    """
    if kind == "woe":
        return WoEBinner(**params)
    if kind not in PREPROCESSOR_KINDS:
        raise ValueError(
            f"unknown preprocessor kind {kind!r}; expected one of {PREPROCESSOR_KINDS}"
        )
    if params:
        raise TypeError(f"preprocessor {kind!r} takes no parameters, got {sorted(params)}")
    numeric, categorical = split_features(features)
    return ColumnTransformer(
        [
            ("num", StandardScaler() if kind == "onehot_scaled" else "passthrough", numeric),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
