"""Model pipelines: preprocessing plus a logistic regression or XGBoost classifier.

Every pipeline has two steps, ``preprocessor`` and ``model``, and takes a
DataFrame with the raw feature columns. Numeric features are standardised for
logistic regression and passed through unscaled for XGBoost (trees do not need
scaling, and raw values keep SHAP explanations readable).
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_risk.data import NUMERIC, SEED

# The settings of the original one-cell training notebook.
LEGACY_XGB_PARAMS = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05}
XGB_FIXED_PARAMS = {"tree_method": "hist", "eval_metric": "logloss",
                    "random_state": SEED, "n_jobs": -1}


def split_features(features: list[str]) -> tuple[list[str], list[str]]:
    """(numeric, categorical) in the given order."""
    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f not in NUMERIC]
    return numeric, categorical


def make_preprocessor(features: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric, categorical = split_features(features)
    return ColumnTransformer([
        ("num", StandardScaler() if scale_numeric else "passthrough", numeric),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False), categorical),
    ])


def logistic_pipeline(features: list[str], **lr_params) -> Pipeline:
    return Pipeline([
        ("preprocessor", make_preprocessor(features, scale_numeric=True)),
        ("model", LogisticRegression(max_iter=2000, **lr_params)),
    ])


def xgb_pipeline(features: list[str], **params) -> Pipeline:
    return Pipeline([
        ("preprocessor", make_preprocessor(features, scale_numeric=False)),
        ("model", XGBClassifier(**{**XGB_FIXED_PARAMS, **params})),
    ])


def margin(pipeline: Pipeline, X) -> np.ndarray:
    """Raw log-odds score of a fitted pipeline (before any calibration)."""
    Xt = pipeline.named_steps["preprocessor"].transform(X)
    model = pipeline.named_steps["model"]
    if isinstance(model, XGBClassifier):
        return model.predict(Xt, output_margin=True).astype(float)
    return model.decision_function(Xt).astype(float)
