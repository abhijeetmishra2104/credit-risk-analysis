"""WoE binning, information value and the WoE scorecard."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score

from credit_risk.woe import OTHER, WoEBinner, information_value, iv_strength, make_scorecard


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 20_000
    y = (rng.random(n) < 0.12).astype(int)
    X = pd.DataFrame(
        {
            "noise": rng.normal(size=n),
            "strong": rng.normal(size=n) + 2.0 * y,
            "cat_noise": rng.choice(["a", "b", "c"], n),
            "cat_strong": np.where(
                y == 1,
                rng.choice(["x", "y"], n, p=[0.8, 0.2]),
                rng.choice(["x", "y"], n, p=[0.2, 0.8]),
            ),
        }
    )
    return X, y


def test_iv_of_unrelated_feature_is_near_zero(data):
    X, y = data
    iv = information_value(X, y).set_index("feature")["iv"]
    assert iv["noise"] < 0.02
    assert iv["cat_noise"] < 0.02


def test_iv_of_separating_feature_is_strong(data):
    X, y = data
    iv = information_value(X, y).set_index("feature")["iv"]
    assert iv["strong"] > 0.3
    assert iv["cat_strong"] > 0.3


def test_iv_table_is_ranked_with_strength(data):
    X, y = data
    table = information_value(X, y)
    assert table["iv"].is_monotonic_decreasing
    assert set(table["strength"]) <= {"useless", "weak", "medium", "strong"}


def test_fitted_woe_values_are_finite(data):
    X, y = data
    binner = WoEBinner().fit(X, y)
    for woe in binner.woe_.values():
        assert np.isfinite(woe).all()
    assert np.isfinite(binner.transform(X).to_numpy()).all()


def test_numeric_bins_respect_minimum_share(data):
    X, y = data
    binner = WoEBinner().fit(X, y)
    table = binner.bin_tables_["strong"]
    assert len(table) <= 10
    assert (table["count"] >= 0.05 * len(X)).all()


def test_unseen_category_gets_zero_woe(data):
    X, y = data
    binner = WoEBinner().fit(X, y)
    new = X.head(3).copy()
    new["cat_strong"] = ["never-seen", "x", None]
    out = binner.transform(new)
    assert out.loc[new.index[0], "cat_strong"] == 0.0
    assert out.loc[new.index[2], "cat_strong"] == 0.0
    assert out.loc[new.index[1], "cat_strong"] != 0.0


def test_rare_levels_merge_into_other():
    rng = np.random.default_rng(0)
    n = 5_000
    cat = rng.choice(["a", "b"], n)
    cat[:20] = "rare"  # 0.4% of rows
    X = pd.DataFrame({"c": cat})
    y = rng.integers(0, 2, n)
    binner = WoEBinner().fit(X, y)
    assert binner.bins_["c"]["labels"] == ["a", "b", OTHER]
    unseen = binner.transform(pd.DataFrame({"c": ["zzz"]}))
    other_woe = binner.woe_["c"][binner.bins_["c"]["labels"].index(OTHER)]
    assert unseen.iloc[0, 0] == pytest.approx(other_woe)


def test_low_cardinality_numeric_gets_one_bin_per_value():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"term": rng.choice([12, 24, 36, 48, 60], 10_000)})
    y = rng.integers(0, 2, 10_000)
    assert len(WoEBinner().fit(X, y).bins_["term"]["labels"]) == 5


def test_woe_sign_follows_risk(data):
    X, y = data
    table = WoEBinner().fit(X, y).bin_tables_["strong"]
    # higher values of 'strong' mean more defaults, so WoE = ln(%good/%bad) falls
    assert table["woe"].iloc[0] > 0 > table["woe"].iloc[-1]


def test_scorecard_works_with_cross_validation(data):
    X, y = data
    scores = cross_val_score(make_scorecard(), X, y, cv=3, scoring="roc_auc")
    assert scores.mean() > 0.8
    proba = make_scorecard().fit(X, y).predict_proba(X.head(5))
    assert proba.shape == (5, 2)


def test_scorecard_margin_matches_probability(data):
    from scipy.special import logit

    from credit_risk.models import margin

    X, y = data
    card = make_scorecard().fit(X, y)
    assert list(card.named_steps) == ["preprocessor", "model"]
    np.testing.assert_allclose(margin(card, X), logit(card.predict_proba(X)[:, 1]), atol=1e-8)


@pytest.mark.parametrize(
    ("iv", "label"), [(0.01, "useless"), (0.05, "weak"), (0.2, "medium"), (0.5, "strong")]
)
def test_iv_strength(iv, label):
    assert iv_strength(iv) == label
