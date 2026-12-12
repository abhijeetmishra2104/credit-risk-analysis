"""Calibration, score scaling and risk bands."""

import numpy as np
import pytest
from scipy.special import expit

from credit_risk.scoring import PlattCalibrator, cross_fit_predict


@pytest.fixture(scope="module")
def miscalibrated():
    """True log-odds = 0.5 * margin - 1: the raw margin is overconfident."""
    rng = np.random.default_rng(42)
    margin = rng.normal(-2, 2, 100_000)
    y = (rng.random(margin.size) < expit(0.5 * margin - 1)).astype(int)
    return margin, y


# --- Platt calibration ---------------------------------------------------------

def test_platt_identity_is_sigmoid_of_margin():
    margin = np.linspace(-6, 6, 25)
    np.testing.assert_allclose(PlattCalibrator(a=1.0, b=0.0).predict(margin), expit(margin))


def test_platt_recovers_true_slope_and_intercept(miscalibrated):
    margin, y = miscalibrated
    cal = PlattCalibrator().fit(margin, y)
    assert cal.a == pytest.approx(0.5, abs=0.02)
    assert cal.b == pytest.approx(-1.0, abs=0.05)


def test_platt_log_odds_is_linear_in_margin():
    cal = PlattCalibrator(a=0.8, b=-0.3)
    np.testing.assert_allclose(cal.log_odds([0.0, 1.0, 2.0]), [-0.3, 0.5, 1.3])


def test_platt_round_trips_through_dict():
    cal = PlattCalibrator(a=0.9, b=0.1)
    assert cal.to_dict() == {"method": "platt", "a": 0.9, "b": 0.1}
    assert PlattCalibrator.from_dict(cal.to_dict()) == cal
    with pytest.raises(ValueError):
        PlattCalibrator.from_dict({"method": "isotonic"})


@pytest.mark.parametrize("method", ["uncalibrated", "platt", "isotonic"])
def test_cross_fit_returns_out_of_fold_probabilities(miscalibrated, method):
    margin, y = miscalibrated
    p = cross_fit_predict(margin, y, method)
    assert p.shape == margin.shape and ((p > 0) & (p < 1)).all()


def test_cross_fit_platt_beats_uncalibrated(miscalibrated):
    margin, y = miscalibrated
    brier = {m: np.mean((cross_fit_predict(margin, y, m) - y) ** 2)
             for m in ("uncalibrated", "platt")}
    assert brier["platt"] < brier["uncalibrated"]
