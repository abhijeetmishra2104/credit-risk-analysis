"""Model pipelines: preprocessing plus a logistic regression or XGBoost classifier.

Every pipeline has two steps, ``preprocessor`` and ``model``, and takes a
DataFrame with the raw feature columns; the preprocessors come from
``credit_risk.features``.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_risk.data import SEED
from credit_risk.features import build_preprocessor

# The settings of the original one-cell training notebook.
LEGACY_XGB_PARAMS = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05}
XGB_FIXED_PARAMS = {
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": SEED,
    "n_jobs": -1,
}


def logistic_pipeline(features: list[str], **lr_params) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(features, "onehot_scaled")),
            ("model", LogisticRegression(max_iter=2000, **lr_params)),
        ]
    )


def xgb_pipeline(features: list[str], **params) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(features, "onehot")),
            ("model", XGBClassifier(**{**XGB_FIXED_PARAMS, **params})),
        ]
    )


def margin(pipeline: Pipeline, X) -> np.ndarray:
    """Raw log-odds score of a fitted pipeline (before any calibration)."""
    Xt = pipeline.named_steps["preprocessor"].transform(X)
    model = pipeline.named_steps["model"]
    if isinstance(model, XGBClassifier):
        return model.predict(Xt, output_margin=True).astype(float)
    return model.decision_function(Xt).astype(float)
