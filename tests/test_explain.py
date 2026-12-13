"""Per-feature explanations: exact additivity, determinism and speed."""

import time

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from credit_risk.data import CATEGORICAL, NUMERIC, load_data, split_data, xy
from credit_risk.explain import (
    explain_one,
    make_explainer,
    original_feature,
    shap_by_feature,
    top_risk_factors,
)
from credit_risk.models import margin, xgb_pipeline
from credit_risk.scoring import PlattCalibrator
from credit_risk.woe import make_scorecard

FEATURES = [
    f for f in NUMERIC + CATEGORICAL if f not in ("InterestRate", "MaritalStatus", "HasDependents")
]


@pytest.fixture(scope="module")
def fitted():
    """WoE scorecard fitted on train, Platt calibrator fitted on validation."""
    train, valid, _ = split_data(load_data())
    card = make_scorecard().fit(*xy(train, FEATURES))
    calibrator = PlattCalibrator().fit(margin(card, valid[FEATURES]), valid["Default"])
    return card, make_explainer(card), calibrator, valid


@pytest.fixture(scope="module")
def rows(fitted):
    *_, valid = fitted
    return valid[FEATURES].sample(20, random_state=42)


def test_contributions_add_up_to_calibrated_log_odds(fitted, rows):
    card, explainer, calibrator, _ = fitted
    for i in range(len(rows)):
        row = rows.iloc[[i]]
        expl = explain_one(card, explainer, row, calibrator)
        target = logit(calibrator.predict(margin(card, row))[0])
        total = expl.attrs["base_value"] + expl["contribution"].sum()
        assert total == pytest.approx(target, abs=1e-6)
        assert expl.attrs["log_odds"] == pytest.approx(target, abs=1e-6)


def test_one_row_per_original_feature_with_raw_values(fitted, rows):
    card, explainer, calibrator, _ = fitted
    row = rows.iloc[[0]]
    expl = explain_one(card, explainer, row, calibrator)
    assert sorted(expl["feature"]) == sorted(FEATURES)
    for _, r in expl.iterrows():
        assert r["value"] == row.iloc[0][r["feature"]]
    assert expl["contribution"].abs().is_monotonic_decreasing


def test_explanations_are_deterministic(fitted, rows):
    card, explainer, calibrator, _ = fitted
    row = rows.iloc[[3]]
    a = explain_one(card, explainer, row, calibrator)
    b = explain_one(card, explainer, row, calibrator)
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs == b.attrs


def test_one_row_is_fast(fitted, rows):
    card, explainer, calibrator, _ = fitted
    row = rows.iloc[[5]]
    explain_one(card, explainer, row, calibrator)  # warm-up
    start = time.perf_counter()
    explain_one(card, explainer, row, calibrator)
    assert time.perf_counter() - start < 0.5


def test_top_risk_factors_are_positive_and_ranked(fitted, rows):
    card, explainer, calibrator, _ = fitted
    expl = explain_one(card, explainer, rows.iloc[[1]], calibrator)
    top = top_risk_factors(expl, n=3)
    assert len(top) <= 3 and (top["contribution"] > 0).all()
    assert top["contribution"].is_monotonic_decreasing
    assert set(top["feature"]) <= set(expl.loc[expl["contribution"] > 0, "feature"])


def test_tree_model_maps_one_hot_columns_back(fitted, rows):
    """XGBoost path: TreeSHAP over one-hot columns, summed per feature."""
    *_, valid = fitted
    sample = valid.sample(3000, random_state=0)
    model = xgb_pipeline(FEATURES, n_estimators=30, max_depth=3).fit(*xy(sample, FEATURES))
    explainer = make_explainer(model)
    per_feature = shap_by_feature(model, explainer, rows)
    assert list(per_feature.columns) == FEATURES
    total = per_feature.sum(axis=1) + float(np.ravel(explainer.expected_value)[0])
    # XGBoost computes margins and TreeSHAP in float32
    np.testing.assert_allclose(total, margin(model, rows), atol=1e-5)


@pytest.mark.parametrize(
    ("encoded", "feature"),
    [
        ("num__Age", "Age"),
        ("cat__Education_Master's", "Education"),
        ("cat__HasCoSigner_Yes", "HasCoSigner"),
        ("LoanTerm", "LoanTerm"),
    ],
)
def test_original_feature_mapping(encoded, feature):
    assert original_feature(encoded, FEATURES) == feature


def test_unknown_encoded_column_raises():
    with pytest.raises(KeyError):
        original_feature("cat__Nope_x", FEATURES)
