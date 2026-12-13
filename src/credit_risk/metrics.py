"""Credit-risk model metrics that hold up under class imbalance.

``y`` is 1 for a default, ``p`` the predicted probability of default (PD).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)

PSI_EPS = 1e-6  # floor for an empty bin's share, so ln() stays finite


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: the largest gap between the score distributions of
    defaults and non-defaults, max |TPR - FPR| over all thresholds."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))


def gini(y, p) -> float:
    """Gini (accuracy ratio) = 2 * AUC - 1."""
    return float(2 * roc_auc_score(y, p) - 1)


def _quantile_bins(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index 0..n_bins-1 by rank, so bins hold (almost) equal counts."""
    ranks = pd.Series(p).rank(method="first").to_numpy()
    return np.minimum(((ranks - 1) * n_bins / len(p)).astype(int), n_bins - 1)


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted PD and observed default rate per quantile bin of p."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = _quantile_bins(p, n_bins)
    return (
        pd.DataFrame({"bin": bins, "y": y, "p": p})
        .groupby("bin")
        .agg(count=("y", "size"), mean_pd=("p", "mean"), default_rate=("y", "mean"))
        .reset_index()
    )


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Count-weighted mean |observed default rate - mean PD| over quantile bins."""
    t = calibration_table(y, p, n_bins)
    return float(np.average((t["default_rate"] - t["mean_pd"]).abs(), weights=t["count"]))


def psi(expected, actual, bins: int = 10, edges=None) -> float:
    """Population stability index of ``actual`` against ``expected``.

    Bins come from the expected distribution's quantiles (or ``edges``, interior
    cut points, when given). PSI = sum (a - e) * ln(a / e) over bin shares.
    Reading: < 0.1 stable, 0.1-0.25 monitor, > 0.25 investigate.
    """
    expected = np.asarray(expected, float)
    actual = np.asarray(actual, float)
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.asarray(edges, float)
    e = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1)
    a = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1)
    e = np.maximum(e / e.sum(), PSI_EPS)
    a = np.maximum(a / a.sum(), PSI_EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_reading(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value <= 0.25:
        return "monitor"
    return "investigate"


def gains_table(y, p, n: int = 10) -> pd.DataFrame:
    """Per risk group (1 = highest PD): count, defaults, default rate, cumulative
    capture of all defaults, and lift over the portfolio default rate."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    group = n - _quantile_bins(p, n)  # highest PD -> group 1
    t = (
        pd.DataFrame({"group": group, "y": y, "p": p})
        .groupby("group")
        .agg(
            count=("y", "size"),
            defaults=("y", "sum"),
            min_pd=("p", "min"),
            max_pd=("p", "max"),
            mean_pd=("p", "mean"),
        )
        .reset_index()
    )
    t["defaults"] = t["defaults"].astype(int)
    overall = y.mean()
    t["default_rate"] = t["defaults"] / t["count"]
    t["cum_count_share"] = t["count"].cumsum() / t["count"].sum()
    t["cum_capture_rate"] = t["defaults"].cumsum() / t["defaults"].sum()
    t["lift"] = t["default_rate"] / overall
    t["cum_lift"] = t["cum_capture_rate"] / t["cum_count_share"]
    return t


def score_metrics(y, p, n_bins: int = 10) -> dict[str, float]:
    """Threshold-free metrics: ranking (AUC, Gini, KS, PR-AUC) and calibration
    (Brier, log loss, ECE). ``pr_auc_baseline`` is the default rate, the PR-AUC
    of a random score."""
    y, p = np.asarray(y), np.asarray(p, float)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "gini": gini(y, p),
        "ks": ks_statistic(y, p),
        "pr_auc": float(average_precision_score(y, p)),
        "pr_auc_baseline": float(np.mean(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins),
    }


def threshold_metrics(y, p, threshold: float) -> dict[str, float]:
    """Outcomes when applicants with PD <= threshold are approved.

    "Positive" is a predicted default (PD > threshold, i.e. declined), so recall
    is the share of defaulters declined and precision the share of declined
    applicants who default.
    """
    y, p = np.asarray(y), np.asarray(p, float)
    declined = p > threshold
    tn, fp, fn, tp = confusion_matrix(y, declined, labels=[0, 1]).ravel()
    approved = ~declined
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "approval_rate": float(approved.mean()),
        "approved_default_rate": float(y[approved].mean()) if approved.any() else float("nan"),
    }
