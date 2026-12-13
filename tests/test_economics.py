"""Loan profit, the profit curve and the cost-based threshold."""

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from credit_risk.economics import (
    THRESHOLDS,
    breakeven_pd,
    loan_profit,
    optimal_threshold,
    profit_curve,
)

ASSUME = {"lgd": 0.45, "cof": 0.04, "avg_balance_factor": 0.5}

# Four loans: two good, two defaulted.
LOANS = pd.DataFrame(
    {
        "LoanAmount": [100_000, 50_000, 80_000, 20_000],
        "InterestRate": [12.0, 20.0, 15.0, 8.0],
        "LoanTerm": [36, 12, 60, 24],
    }
)
Y = np.array([0, 0, 1, 1])
PD = np.array([0.05, 0.10, 0.30, 0.20])
# good:   100000 * (0.12 - 0.04) * 3 * 0.5 = 12000
#          50000 * (0.20 - 0.04) * 1 * 0.5 =  4000
# bad:   -0.45 * 80000 = -36000;  -0.45 * 20000 = -9000
HAND = np.array([12_000.0, 4_000.0, -36_000.0, -9_000.0])


def test_loan_profit_matches_hand_calculation():
    got = loan_profit(Y, LOANS["LoanAmount"], LOANS["InterestRate"], LOANS["LoanTerm"], **ASSUME)
    np.testing.assert_allclose(got, HAND)


def test_profit_curve_on_hand_example():
    curve = profit_curve(Y, PD, LOANS, thresholds=[0.0, 0.05, 0.1, 0.2, 0.3], **ASSUME)
    np.testing.assert_allclose(curve["profit"], [0, 12_000, 16_000, 7_000, -29_000])
    np.testing.assert_allclose(curve["approval_rate"], [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(curve["approved_default_rate"].iloc[1:], [0, 0, 1 / 3, 0.5])


def test_curve_at_one_equals_approve_all():
    curve = profit_curve(Y, PD, LOANS, thresholds=[1.0], **ASSUME)
    assert curve["profit"].iloc[0] == pytest.approx(HAND.sum())
    assert curve["approval_rate"].iloc[0] == 1.0


def test_optimal_threshold_on_hand_example():
    t, profit, rate = optimal_threshold(Y, PD, LOANS, thresholds=[0.05, 0.1, 0.2, 0.3], **ASSUME)
    assert (t, profit, rate) == pytest.approx((0.1, 16_000, 0.5))


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(42)
    n = 50_000
    pd_ = rng.beta(2, 14, n)
    y = (rng.random(n) < pd_).astype(int)
    loans = pd.DataFrame(
        {
            "LoanAmount": rng.integers(5_000, 250_000, n),
            "InterestRate": rng.uniform(2, 25, n),
            "LoanTerm": rng.choice([12, 24, 36, 48, 60], n),
        }
    )
    return y, pd_, loans


def test_optimal_threshold_is_on_the_grid(synthetic):
    y, pd_, loans = synthetic
    t, _, _ = optimal_threshold(y, pd_, loans, **ASSUME)
    assert t in THRESHOLDS
    assert THRESHOLDS[0] == 0.01 and THRESHOLDS[-1] == 0.6 and len(THRESHOLDS) == 119


def test_higher_lgd_never_raises_threshold(synthetic):
    y, pd_, loans = synthetic
    ts = [
        optimal_threshold(y, pd_, loans, **{**ASSUME, "lgd": lgd})[0]
        for lgd in (0.2, 0.3, 0.45, 0.6, 0.8)
    ]
    assert all(a >= b for a, b in pairwise(ts)), ts


def test_breakeven_pd_closed_form():
    # m = (0.15 - 0.04) * 3 * 0.5 = 0.165; 0.165 / (0.165 + 0.45)
    assert breakeven_pd(15.0, 36, **ASSUME) == pytest.approx(0.165 / 0.615)
    # a loan priced below its funding cost never breaks even
    assert breakeven_pd(3.0, 36, **ASSUME) < 0
