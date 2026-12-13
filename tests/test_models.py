"""Pipeline builders and the raw-margin helper."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from credit_risk.models import logistic_pipeline, margin, split_features, xgb_pipeline

FEATURES = ["Age", "Income", "Education", "HasCoSigner"]


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(42)
    n = 3_000
    X = pd.DataFrame({
        "Age": rng.integers(18, 70, n),
        "Income": rng.integers(15_000, 150_000, n),
        "Education": rng.choice(["High School", "Bachelor's", "PhD"], n),
        "HasCoSigner": rng.choice(["Yes", "No"], n),
    })
    logit_p = -2 - 0.03 * (X["Age"] - 40) + 0.5 * (X["HasCoSigner"] == "No")
    y = (rng.random(n) < 1 / (1 + np.exp(-logit_p))).astype(int)
    return X, y


def test_split_features_keeps_order():
    assert split_features(FEATURES) == (["Age", "Income"], ["Education", "HasCoSigner"])


@pytest.mark.parametrize("builder", [logistic_pipeline, xgb_pipeline])
def test_margin_is_logit_of_probability(frame, builder):
    X, y = frame
    pipe = builder(FEATURES, **({"n_estimators": 20} if builder is xgb_pipeline else {}))
    pipe.fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    np.testing.assert_allclose(margin(pipe, X), logit(p), atol=1e-5)


def test_xgb_passes_numerics_through_unscaled(frame):
    X, y = frame
    pre = xgb_pipeline(FEATURES).named_steps["preprocessor"].fit(X)
    names = list(pre.get_feature_names_out())
    out = pre.transform(X)
    np.testing.assert_array_equal(out[:, names.index("num__Age")], X["Age"])
    # binary categoricals keep one column, others one per level
    assert "cat__HasCoSigner_Yes" in names and "cat__HasCoSigner_No" not in names
    assert {"cat__Education_PhD", "cat__Education_High School"} <= set(names)


def test_unseen_category_does_not_fail(frame):
    X, y = frame
    pipe = logistic_pipeline(FEATURES).fit(X, y)
    row = X.head(1).assign(Education="Diploma")
    assert 0 < pipe.predict_proba(row)[0, 1] < 1
