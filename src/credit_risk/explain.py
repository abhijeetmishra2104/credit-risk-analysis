"""Per-applicant explanations at the level of the original input features.

SHAP values are computed in the model's raw margin (log-odds) space and summed
over the encoded columns of each original feature (e.g. every one-hot column of
Education). With a Platt calibrator (calibrated log-odds = a * margin + b),
contributions are scaled by ``a`` and the base value is a * E[margin] + b, so

    base_value + sum(contributions) == logit(calibrated PD)

holds exactly (up to floating-point rounding).

The WoE scorecard and logistic regression use shap.LinearExplainer, whose
reference point is the mean encoded training row; for the scorecard that mean is
computed from the fitted bin counts, so no training data is needed at run time.
XGBoost uses shap.TreeExplainer (exact TreeSHAP).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.scoring import PlattCalibrator
from credit_risk.woe import WoEBinner


def _woe_reference(binner: WoEBinner) -> np.ndarray:
    """Count-weighted mean WoE of every feature on the data the binner was fitted on."""
    return np.array(
        [
            np.average(binner.woe_[f], weights=binner.bin_tables_[f]["count"])
            for f in binner.feature_names_in_
        ]
    )


def make_explainer(pipeline: Pipeline, background: pd.DataFrame | None = None):
    """SHAP explainer for the pipeline's model, in raw margin space.

    ``background`` (raw feature rows) is needed only for a logistic model whose
    preprocessor is not a WoEBinner.
    """
    pre, model = pipeline.named_steps["preprocessor"], pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        if isinstance(pre, WoEBinner) and background is None:
            mean = _woe_reference(pre)
            return shap.LinearExplainer(model, (mean, np.eye(len(mean))))
        if background is None:
            raise ValueError("a background sample is needed for this logistic pipeline")
        return shap.LinearExplainer(model, np.asarray(pre.transform(background), float))
    return shap.TreeExplainer(model)


def encoded_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["preprocessor"].get_feature_names_out())


def original_feature(encoded: str, features: list[str]) -> str:
    """Map an encoded column name back to its input feature.

    'num__Age' -> 'Age'; "cat__Education_Master's" -> 'Education'; WoE columns
    already carry the original name.
    """
    name = encoded.split("__", 1)[1] if "__" in encoded else encoded
    if name in features:
        return name
    matches = [f for f in features if name.startswith(f + "_")]
    if not matches:
        raise KeyError(f"cannot map encoded column {encoded!r} to a feature")
    return max(matches, key=len)


def shap_by_feature(pipeline: Pipeline, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Raw-margin SHAP values summed per original feature (rows of X x features)."""
    features = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    Xt = np.asarray(pipeline.named_steps["preprocessor"].transform(X), float)
    values = np.asarray(explainer.shap_values(Xt), float).reshape(len(X), -1)
    owner = [original_feature(n, features) for n in encoded_names(pipeline)]
    per_column = pd.DataFrame(values, columns=owner, index=X.index)
    return per_column.T.groupby(level=0, sort=False).sum().T[features]


def explain_one(
    pipeline: Pipeline, explainer, row_df: pd.DataFrame, calibrator: PlattCalibrator
) -> pd.DataFrame:
    """One row per original feature: feature, value (raw input) and contribution
    (calibrated log-odds), sorted by |contribution|. ``attrs`` carries base_value,
    log_odds and pd, with base_value + sum(contribution) == log_odds."""
    if len(row_df) != 1:
        raise ValueError("explain_one takes exactly one row")
    margin_shap = shap_by_feature(pipeline, explainer, row_df).iloc[0]
    table = pd.DataFrame(
        {
            "feature": margin_shap.index,
            "value": [row_df.iloc[0][f] for f in margin_shap.index],
            "contribution": calibrator.a * margin_shap.to_numpy(),
        }
    )
    table = table.reindex(
        table["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    expected = float(np.ravel(explainer.expected_value)[0])
    base_value = calibrator.a * expected + calibrator.b
    log_odds = base_value + float(table["contribution"].sum())
    table.attrs.update(base_value=base_value, log_odds=log_odds, pd=float(expit(log_odds)))
    return table


def top_risk_factors(explanation: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The n features that raised the predicted risk the most (positive
    contributions only): the basis of adverse-action reason codes."""
    raising = explanation[explanation["contribution"] > 0]
    return raising.nlargest(n, "contribution").reset_index(drop=True)
