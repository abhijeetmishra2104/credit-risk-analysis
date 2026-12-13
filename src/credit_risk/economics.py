"""Loan economics and the cost-based approval threshold.

A good loan (y = 0) earns its interest margin over its life:
    LoanAmount * (InterestRate/100 - cof) * (term/12) * avg_balance_factor
where avg_balance_factor approximates the average outstanding balance of an
amortising loan as a share of the original amount. A defaulted loan (y = 1)
loses LGD * LoanAmount (exposure at default taken as the full amount, a
conservative simplification).

Approving every applicant with PD <= t and summing realised profit over a grid
of t gives the profit curve; t* is where it peaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Stated assumptions (also stored in the model metadata).
LGD = 0.45  # Basel foundation-IRB LGD for senior unsecured exposures
COST_OF_FUNDS = 0.04
AVG_BALANCE_FACTOR = 0.5
DEFAULT_ASSUMPTIONS = {"lgd": LGD, "cof": COST_OF_FUNDS, "avg_balance_factor": AVG_BALANCE_FACTOR}
THRESHOLDS = np.round(np.arange(0.01, 0.60 + 1e-9, 0.005), 3)


def loan_profit(
    y,
    loan_amount,
    interest_rate,
    term_months,
    lgd: float = LGD,
    cof: float = COST_OF_FUNDS,
    avg_balance_factor: float = AVG_BALANCE_FACTOR,
) -> np.ndarray:
    """Realised profit of each loan if it is approved."""
    y = np.asarray(y)
    amount = np.asarray(loan_amount, float)
    margin = np.asarray(interest_rate, float) / 100 - cof
    good = amount * margin * (np.asarray(term_months, float) / 12) * avg_balance_factor
    return np.where(y == 1, -lgd * amount, good)


def _loan_profits(y, loan_df: pd.DataFrame, **assumptions) -> np.ndarray:
    return loan_profit(
        y, loan_df["LoanAmount"], loan_df["InterestRate"], loan_df["LoanTerm"], **assumptions
    )


def profit_curve(
    y, pd_, loan_df: pd.DataFrame, thresholds=THRESHOLDS, **assumptions
) -> pd.DataFrame:
    """Total realised profit, approval rate and approved default rate when every
    applicant with PD <= t is approved, for each t in ``thresholds``."""
    y, pd_ = np.asarray(y), np.asarray(pd_, float)
    profits = _loan_profits(y, loan_df, **assumptions)
    order = np.argsort(pd_, kind="stable")
    sorted_pd = pd_[order]
    cum_profit = np.concatenate([[0.0], np.cumsum(profits[order])])
    cum_defaults = np.concatenate([[0], np.cumsum(y[order])])
    thresholds = np.asarray(thresholds, float)
    n_approved = np.searchsorted(sorted_pd, thresholds, side="right")
    with np.errstate(invalid="ignore", divide="ignore"):
        approved_default_rate = np.where(
            n_approved > 0, cum_defaults[n_approved] / n_approved, np.nan
        )
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "profit": cum_profit[n_approved],
            "n_approved": n_approved,
            "approval_rate": n_approved / len(y),
            "approved_default_rate": approved_default_rate,
        }
    )


def optimal_threshold(
    y, pd_, loan_df: pd.DataFrame, thresholds=THRESHOLDS, **assumptions
) -> tuple[float, float, float]:
    """(t*, profit at t*, approval rate at t*); the lowest t on a tie."""
    curve = profit_curve(y, pd_, loan_df, thresholds, **assumptions)
    best = curve.loc[curve["profit"].idxmax()]
    return float(best["threshold"]), float(best["profit"]), float(best["approval_rate"])


def breakeven_pd(
    interest_rate,
    term_months,
    lgd: float = LGD,
    cof: float = COST_OF_FUNDS,
    avg_balance_factor: float = AVG_BALANCE_FACTOR,
):
    """Closed form: a loan's expected profit is positive when PD < m / (m + LGD),
    with m the lifetime margin per unit of exposure."""
    m = (
        (np.asarray(interest_rate, float) / 100 - cof)
        * (np.asarray(term_months, float) / 12)
        * avg_balance_factor
    )
    return m / (m + lgd)
