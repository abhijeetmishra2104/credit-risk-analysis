"""From a model's raw margin to a calibrated PD.

Platt scaling fits calibrated log-odds = a * margin + b. Because that map is
linear in the margin, per-feature contributions to the margin, multiplied by
``a``, still add up exactly to the calibrated log-odds: the explanation shown
to a user and the PD shown next to it agree exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas  # imported by name: `pd` means probability of default here
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


@dataclass
class PlattCalibrator:
    """Calibrated PD = sigmoid(a * margin + b)."""

    a: float = 1.0
    b: float = 0.0

    def fit(self, margin, y) -> PlattCalibrator:
        # C=1e6: effectively unregularised, a plain 1-D logistic regression.
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(np.asarray(margin, float).reshape(-1, 1), np.asarray(y))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def log_odds(self, margin) -> np.ndarray:
        return self.a * np.asarray(margin, float) + self.b

    def predict(self, margin) -> np.ndarray:
        return expit(self.log_odds(margin))

    def to_dict(self) -> dict:
        return {"method": "platt", **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> PlattCalibrator:
        if d.get("method", "platt") != "platt":
            raise ValueError(f"not a Platt calibrator: {d.get('method')!r}")
        return cls(a=float(d["a"]), b=float(d["b"]))


class IsotonicCalibrator:
    """Monotone step-function calibration of the margin (comparison only)."""

    def fit(self, margin, y) -> IsotonicCalibrator:
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
        self.iso_.fit(np.asarray(margin, float), np.asarray(y, float))
        return self

    def predict(self, margin) -> np.ndarray:
        return self.iso_.predict(np.asarray(margin, float))


class Uncalibrated:
    """sigmoid(margin): the model's own probability."""

    def fit(self, margin, y) -> Uncalibrated:
        return self

    def predict(self, margin) -> np.ndarray:
        return expit(np.asarray(margin, float))


CALIBRATORS = {
    "uncalibrated": Uncalibrated,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
}


def cross_fit_predict(margin, y, method: str, n_folds: int = 2, seed: int = 42) -> np.ndarray:
    """Out-of-fold calibrated PDs: fit on one fold, predict the other(s)."""
    margin, y = np.asarray(margin, float), np.asarray(y)
    out = np.empty_like(margin)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for fit_idx, pred_idx in folds.split(margin.reshape(-1, 1), y):
        calibrator = CALIBRATORS[method]().fit(margin[fit_idx], y[fit_idx])
        out[pred_idx] = calibrator.predict(margin[pred_idx])
    return out


# --- Score scaling -------------------------------------------------------------
#
# Points-to-double-odds (PDO) scaling, as used by credit scorecards:
#     score = offset + factor * ln(odds_good),  odds_good = (1 - PD) / PD,
#     factor = PDO / ln 2,  offset = anchor_score - factor * ln(anchor_odds).
# Every PDO points doubles the odds of repayment. A higher score is better.

PD_FLOOR = 1e-12  # keeps ln(odds) finite at PD 0 or 1; such scores are clipped anyway
PDO_CANDIDATES = (20, 30, 40, 50, 60, 80)


@dataclass(frozen=True)
class ScoreScale:
    anchor_score: float = 600.0
    anchor_odds: float = 7.6  # odds_good at the anchor: the portfolio's base odds
    pdo: float = 40.0
    min: float = 300.0
    max: float = 900.0

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.anchor_score - self.factor * np.log(self.anchor_odds)

    def to_dict(self) -> dict:
        return asdict(self)


def pd_to_score(pd, scale: ScoreScale, clip: bool = True):
    """Risk Score for a PD (array or scalar); clipped to [scale.min, scale.max]."""
    p = np.clip(np.asarray(pd, float), PD_FLOOR, 1 - PD_FLOOR)
    score = scale.offset + scale.factor * np.log((1 - p) / p)
    return np.clip(score, scale.min, scale.max) if clip else score


def score_to_pd(score, scale: ScoreScale):
    """Inverse of pd_to_score (exact inside the unclipped range)."""
    odds_good = np.exp((np.asarray(score, float) - scale.offset) / scale.factor)
    return 1 / (1 + odds_good)


def choose_pdo(
    pds,
    anchor_odds: float,
    anchor_score: float = 600.0,
    lo: float = 300.0,
    hi: float = 900.0,
    candidates=PDO_CANDIDATES,
    quantiles=(0.01, 0.99),
) -> tuple[float, pandas.DataFrame]:
    """Largest candidate PDO whose unclipped scores for the given PD quantiles
    stay inside [lo, hi], plus the table of every candidate's scores."""
    q_lo, q_hi = np.quantile(np.asarray(pds, float), quantiles)
    rows = []
    for pdo in candidates:
        scale = ScoreScale(anchor_score, anchor_odds, pdo, lo, hi)
        s_best = float(pd_to_score(q_lo, scale, clip=False))  # lowest PD -> highest score
        s_worst = float(pd_to_score(q_hi, scale, clip=False))
        rows.append(
            {
                "pdo": pdo,
                f"score at PD p{quantiles[0]:.0%}": s_best,
                f"score at PD p{quantiles[1]:.0%}": s_worst,
                "fits": lo <= s_worst and s_best <= hi,
            }
        )
    table = pandas.DataFrame(rows)
    fitting = table.loc[table["fits"], "pdo"]
    if fitting.empty:
        raise ValueError("no candidate PDO keeps the PD quantiles inside the score range")
    return float(fitting.max()), table


# --- Risk bands ----------------------------------------------------------------

BAND_SPECS = (  # (name, severity, upper PD edge as a multiple of the threshold t*)
    ("Approve – standard pricing", "success", 0.5),
    ("Approve – risk-based pricing", "info", 1.0),
    ("Refer to manual review", "warning", 1.5),
    ("Decline", "error", None),  # None: up to PD 1
)


def make_bands(threshold_pd: float, scale: ScoreScale, specs=BAND_SPECS) -> list[dict]:
    """Bands in PD space tied to the cost-based threshold t*, best first.

    A PD belongs to the first band whose ``pd_max`` it does not exceed. The
    same edges as score cut-offs: a score belongs to the first band whose
    ``score_min`` it reaches. ``specs`` is a sequence of (name, severity,
    multiple of the threshold or None for PD 1), best band first.
    """
    bands = []
    for name, severity, multiple in specs:
        pd_max = 1.0 if multiple is None else multiple * threshold_pd
        if not 0 < pd_max <= 1:
            raise ValueError(f"band edge {pd_max} outside (0, 1]: threshold too high")
        bands.append(
            {
                "name": name,
                "severity": severity,
                "pd_max": float(pd_max),
                "score_min": float(pd_to_score(pd_max, scale)),
            }
        )
    return bands


def assign_band(pd: float, bands: list[dict]) -> dict:
    """The band a PD falls in (PD above every edge falls in the last band)."""
    for band in bands:
        if pd <= band["pd_max"]:
            return band
    return bands[-1]
