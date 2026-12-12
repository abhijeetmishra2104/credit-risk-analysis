"""From a model's raw margin to a calibrated PD.

Platt scaling fits calibrated log-odds = a * margin + b. Because that map is
linear in the margin, per-feature contributions to the margin, multiplied by
``a``, still add up exactly to the calibrated log-odds: the explanation shown
to a user and the PD shown next to it agree exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


@dataclass
class PlattCalibrator:
    """Calibrated PD = sigmoid(a * margin + b)."""

    a: float = 1.0
    b: float = 0.0

    def fit(self, margin, y) -> "PlattCalibrator":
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
    def from_dict(cls, d: dict) -> "PlattCalibrator":
        if d.get("method", "platt") != "platt":
            raise ValueError(f"not a Platt calibrator: {d.get('method')!r}")
        return cls(a=float(d["a"]), b=float(d["b"]))


class IsotonicCalibrator:
    """Monotone step-function calibration of the margin (comparison only)."""

    def fit(self, margin, y) -> "IsotonicCalibrator":
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
        self.iso_.fit(np.asarray(margin, float), np.asarray(y, float))
        return self

    def predict(self, margin) -> np.ndarray:
        return self.iso_.predict(np.asarray(margin, float))


class Uncalibrated:
    """sigmoid(margin): the model's own probability."""

    def fit(self, margin, y) -> "Uncalibrated":
        return self

    def predict(self, margin) -> np.ndarray:
        return expit(np.asarray(margin, float))


CALIBRATORS = {"uncalibrated": Uncalibrated, "platt": PlattCalibrator,
               "isotonic": IsotonicCalibrator}


def cross_fit_predict(margin, y, method: str, n_folds: int = 2, seed: int = 42) -> np.ndarray:
    """Out-of-fold calibrated PDs: fit on one fold, predict the other(s)."""
    margin, y = np.asarray(margin, float), np.asarray(y)
    out = np.empty_like(margin)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for fit_idx, pred_idx in folds.split(margin.reshape(-1, 1), y):
        calibrator = CALIBRATORS[method]().fit(margin[fit_idx], y[fit_idx])
        out[pred_idx] = calibrator.predict(margin[pred_idx])
    return out
