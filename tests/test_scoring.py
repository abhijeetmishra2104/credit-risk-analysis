"""Calibration, score scaling and risk bands."""

from itertools import pairwise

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
    brier = {
        m: np.mean((cross_fit_predict(margin, y, m) - y) ** 2) for m in ("uncalibrated", "platt")
    }
    assert brier["platt"] < brier["uncalibrated"]


# --- Score scaling ---------------------------------------------------------------

from credit_risk.scoring import (  # noqa: E402
    ScoreScale,
    assign_band,
    choose_pdo,
    make_bands,
    pd_to_score,
    score_to_pd,
)

SCALE = ScoreScale(anchor_score=600, anchor_odds=7.6, pdo=40, min=300, max=900)


def test_anchor_odds_map_to_anchor_score():
    pd_at_anchor = 1 / (1 + 7.6)
    assert pd_to_score(pd_at_anchor, SCALE) == pytest.approx(600)


def test_score_falls_strictly_as_pd_rises():
    pds = np.linspace(0.01, 0.6, 200)
    assert (np.diff(pd_to_score(pds, SCALE)) < 0).all()


def test_doubling_odds_adds_pdo_points():
    odds = np.array([2.0, 4.0, 8.0, 16.0])
    scores = pd_to_score(1 / (1 + odds), SCALE)
    np.testing.assert_allclose(np.diff(scores), 40)


def test_score_to_pd_inverts_pd_to_score():
    pds = np.linspace(0.01, 0.7, 100)
    scores = pd_to_score(pds, SCALE, clip=False)
    assert ((scores > 300) & (scores < 900)).all()
    np.testing.assert_allclose(score_to_pd(scores, SCALE), pds, rtol=1e-10)


def test_scores_are_clipped_to_range():
    assert pd_to_score(1e-9, SCALE) == 900
    assert pd_to_score(0.9999, SCALE) == 300
    assert pd_to_score(0.0, SCALE) == 900 and pd_to_score(1.0, SCALE) == 300


def test_choose_pdo_takes_largest_that_fits():
    pds = np.random.default_rng(0).uniform(0.02, 0.45, 10_000)
    pdo, table = choose_pdo(pds, anchor_odds=7.6)
    assert pdo in table.loc[table["fits"], "pdo"].tolist()
    assert all(not fits for p, fits in zip(table["pdo"], table["fits"], strict=True) if p > pdo)


def test_choose_pdo_rejects_impossible_range():
    with pytest.raises(ValueError):
        choose_pdo([1e-9, 0.999999], anchor_odds=7.6, lo=590, hi=610)


# --- Bands -----------------------------------------------------------------------

T_STAR = 0.2
BANDS = make_bands(T_STAR, SCALE)


def test_bands_are_tied_to_threshold():
    assert [b["pd_max"] for b in BANDS] == pytest.approx([0.1, 0.2, 0.3, 1.0])
    assert [b["severity"] for b in BANDS] == ["success", "info", "warning", "error"]


def test_bands_cover_unit_interval_without_gaps_or_overlaps():
    edges = [0.0] + [b["pd_max"] for b in BANDS]
    assert edges[-1] == 1.0
    assert all(lo < hi for lo, hi in pairwise(edges))
    for pd in np.linspace(0, 1, 1001):
        hits = [
            b
            for lo, b in zip(edges[:-1], BANDS, strict=True)
            if lo < pd <= b["pd_max"] or (pd == 0 and lo == 0)
        ]
        assert len(hits) == 1
        assert assign_band(pd, BANDS) is hits[0]


def test_band_edges_belong_to_the_better_band():
    assert assign_band(0.1, BANDS)["severity"] == "success"
    assert assign_band(0.1 + 1e-9, BANDS)["severity"] == "info"
    assert assign_band(0.2, BANDS)["severity"] == "info"
    assert assign_band(0.30001, BANDS)["severity"] == "error"


def test_score_cutoffs_match_pd_edges():
    for band in BANDS[:-1]:
        assert band["score_min"] == pytest.approx(pd_to_score(band["pd_max"], SCALE))
    assert [b["score_min"] for b in BANDS] == sorted((b["score_min"] for b in BANDS), reverse=True)


def test_threshold_too_high_for_bands_fails():
    with pytest.raises(ValueError):
        make_bands(0.7, SCALE)


def test_band_specs_can_be_passed_in():
    bands = make_bands(0.2, SCALE, [("Approve", "success", 1.0), ("Decline", "error", None)])
    assert [(b["name"], b["pd_max"]) for b in bands] == [("Approve", 0.2), ("Decline", 1.0)]
