"""Preprocessor builders shared by the notebooks and the training CLI."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from credit_risk.features import build_preprocessor, split_features
from credit_risk.woe import WoEBinner

FEATURES = ["Age", "Income", "Education", "HasCoSigner"]


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    n = 500
    return pd.DataFrame(
        {
            "Age": rng.integers(18, 70, n),
            "Income": rng.integers(15_000, 150_000, n),
            "Education": rng.choice(["High School", "Bachelor's", "PhD"], n),
            "HasCoSigner": rng.choice(["Yes", "No"], n),
        }
    )


def test_split_features_keeps_order():
    assert split_features(FEATURES) == (["Age", "Income"], ["Education", "HasCoSigner"])


def test_woe_kind_passes_parameters_to_the_binner():
    pre = build_preprocessor(FEATURES, "woe", max_bins=4, min_bin_share=0.1)
    assert isinstance(pre, WoEBinner)
    assert (pre.max_bins, pre.min_bin_share) == (4, 0.1)


def test_onehot_scaled_standardises_numerics(frame):
    out = build_preprocessor(FEATURES, "onehot_scaled").fit_transform(frame)
    # Age, Income, then Education (3 levels) and HasCoSigner (binary: one column)
    assert out.shape == (len(frame), 2 + 3 + 1)
    np.testing.assert_allclose(out[:, :2].mean(axis=0), 0, atol=1e-9)


def test_onehot_passes_numerics_through(frame):
    pre = build_preprocessor(FEATURES, "onehot")
    assert isinstance(pre, ColumnTransformer)
    out = pre.fit_transform(frame)
    np.testing.assert_array_equal(out[:, 0], frame["Age"])


def test_unknown_kind_and_stray_parameters_are_rejected():
    with pytest.raises(ValueError, match="unknown preprocessor kind"):
        build_preprocessor(FEATURES, "binned")
    with pytest.raises(TypeError, match="takes no parameters"):
        build_preprocessor(FEATURES, "onehot", max_bins=3)
