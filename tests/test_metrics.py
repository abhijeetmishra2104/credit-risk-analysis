"""Credit-risk metrics: KS, Gini, PSI, ECE, the gains table and summaries."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.metrics import (
    calibration_table,
    expected_calibration_error,
    gains_table,
    gini,
    ks_statistic,
    psi,
    psi_reading,
    score_metrics,
    threshold_metrics,
)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="module")
def calibrated(rng):
    """y ~ Bernoulli(p): p is perfectly calibrated by construction."""
    p = rng.uniform(0.01, 0.6, 200_000)
    y = (rng.random(p.size) < p).astype(int)
    return y, p


def test_ks_is_one_for_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert ks_statistic(y, p) == pytest.approx(1.0)


def test_ks_is_near_zero_for_random_scores(rng):
    y = rng.integers(0, 2, 100_000)
    p = rng.random(100_000)
    assert ks_statistic(y, p) < 0.02  # 99% bound for n=100k is about 0.010


def test_gini_is_two_auc_minus_one(calibrated):
    y, p = calibrated
    assert gini(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_psi_of_identical_samples_is_zero(rng):
    x = rng.normal(size=50_000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_rises_with_shift(rng):
    x = rng.normal(size=50_000)
    small, large = psi(x, x + 0.1), psi(x, x + 1.0)
    assert 0 < small < large
    assert psi_reading(small) == "stable"
    assert psi_reading(large) == "investigate"


def test_psi_handles_empty_bins(rng):
    x = rng.normal(size=10_000)
    value = psi(x, x + 100)  # every actual value lands in the top bin
    assert np.isfinite(value) and value > 1


def test_psi_accepts_fixed_edges(rng):
    x = rng.normal(size=10_000)
    edges = np.quantile(x, np.linspace(0, 1, 11)[1:-1])
    assert psi(x, x, edges=edges) == pytest.approx(psi(x, x))


def test_ece_is_near_zero_when_calibrated(calibrated):
    y, p = calibrated
    assert expected_calibration_error(y, p) < 0.01


def test_ece_detects_miscalibration(calibrated):
    y, p = calibrated
    assert expected_calibration_error(y, np.clip(p * 1.5, 0, 1)) > 0.05


def test_calibration_table_uses_equal_count_bins(calibrated):
    y, p = calibrated
    t = calibration_table(y, p, n_bins=10)
    assert len(t) == 10 and (t["count"] == len(y) // 10).all()
    assert t["mean_pd"].is_monotonic_increasing


def test_gains_table_capture_reaches_one_and_never_falls(calibrated):
    y, p = calibrated
    t = gains_table(y, p)
    assert len(t) == 10
    assert t["cum_capture_rate"].is_monotonic_increasing
    assert t["cum_capture_rate"].iloc[-1] == pytest.approx(1.0)
    assert t["count"].sum() == len(y) and t["defaults"].sum() == y.sum()


def test_gains_table_orders_risk_highest_first(calibrated):
    y, p = calibrated
    t = gains_table(y, p)
    assert t["mean_pd"].is_monotonic_decreasing
    assert t["lift"].iloc[0] > 1 > t["lift"].iloc[-1]
    assert t["cum_lift"].iloc[-1] == pytest.approx(1.0)


def test_score_metrics_keys_and_ranges(calibrated):
    y, p = calibrated
    m = score_metrics(y, p)
    assert set(m) == {
        "roc_auc",
        "gini",
        "ks",
        "pr_auc",
        "pr_auc_baseline",
        "brier",
        "log_loss",
        "ece",
    }
    assert 0.5 < m["roc_auc"] < 1 and m["pr_auc"] > m["pr_auc_baseline"]


def test_threshold_metrics_on_hand_example():
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.05, 0.30, 0.40, 0.10, 0.50])
    m = threshold_metrics(y, p, threshold=0.2)
    # approved: rows 0 and 3 (one default); declined: rows 1, 2, 4 (one default)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 2, 1, 1)
    assert m["approval_rate"] == pytest.approx(0.4)
    assert m["approved_default_rate"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(0.5)
