"""Weight-of-evidence (WoE) binning, information value (IV) and a WoE scorecard.

WoE of a bin = ln(%good / %bad), where %good is the bin's share of all
non-defaults and %bad its share of all defaults. IV = sum over bins of
(%good - %bad) * WoE. Usual reading of IV: < 0.02 useless, 0.02-0.1 weak,
0.1-0.3 medium, > 0.3 strong.

Numeric features get up to ``max_bins`` quantile bins, falling back to fewer
bins until every bin holds at least ``min_bin_share`` of rows and at least one
default and one non-default. Categorical levels rarer than ``rare_share`` are
merged into "Other". Unseen categories and missing values transform to WoE 0,
the WoE of the portfolio as a whole.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

OTHER = "Other"
EMPTY_COUNT = 0.5  # added to an empty good/bad count so WoE stays finite


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    return "strong"


def _woe_iv(good: np.ndarray, bad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin WoE and IV contribution from per-bin good and bad counts."""
    good = np.where(good == 0, EMPTY_COUNT, good).astype(float)
    bad = np.where(bad == 0, EMPTY_COUNT, bad).astype(float)
    pg, pb = good / good.sum(), bad / bad.sum()
    woe = np.log(pg / pb)
    return woe, (pg - pb) * woe


def _quantile_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Distinct interior cut points at the 1/n, ..., (n-1)/n quantiles.

    inverted_cdf returns observed values, so discrete features get no empty
    bins; a cut at the maximum would leave the top bin empty, so it is dropped.
    """
    x = x[~np.isnan(x)]
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1], method="inverted_cdf")
    qs = np.unique(qs)
    return qs[qs < x.max()]


def _numeric_bins(x: np.ndarray, y: np.ndarray, max_bins: int, min_share: float) -> np.ndarray:
    """Interior edges of the largest quantile binning that passes the bin checks."""
    for n_bins in range(max_bins, 1, -1):
        edges = _quantile_edges(x, n_bins)
        idx = np.searchsorted(edges, x, side="left")  # bin i is (edge[i-1], edge[i]]
        counts = np.bincount(idx, minlength=len(edges) + 1)
        events = np.bincount(idx, weights=y, minlength=len(edges) + 1)
        if (counts >= min_share * len(x)).all() and (events > 0).all() and (events < counts).all():
            return edges
    return np.array([])  # one bin: the feature carries no usable signal


class WoEBinner(BaseEstimator, TransformerMixin):
    """Replace every feature by the WoE of the bin its value falls in."""

    def __init__(
        self,
        max_bins: int = 10,
        min_bin_share: float = 0.05,
        rare_share: float = 0.01,
        categorical: list[str] | None = None,
    ):
        self.max_bins = max_bins
        self.min_bin_share = min_bin_share
        self.rare_share = rare_share
        self.categorical = categorical

    def _is_categorical(self, X: pd.DataFrame, col: str) -> bool:
        if self.categorical is not None:
            return col in self.categorical
        return not pd.api.types.is_numeric_dtype(X[col])

    def _bin_index(self, col: str, values: pd.Series) -> np.ndarray:
        """Bin number for each value; -1 for unseen categories and missing values."""
        spec = self.bins_[col]
        if spec["kind"] == "categorical":
            mapped = values.astype(object).map(spec["groups"])
            mapped = mapped.where(values.notna(), -1)
            return mapped.fillna(spec["groups"].get(OTHER, -1)).astype(int).to_numpy()
        x = values.to_numpy(dtype=float)
        idx = np.searchsorted(spec["edges"], x, side="left")
        return np.where(np.isnan(x), -1, idx)

    def fit(self, X: pd.DataFrame, y) -> WoEBinner:
        X = pd.DataFrame(X)
        y = np.asarray(y).astype(float)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.bins_, self.woe_, self.iv_, self.bin_tables_ = {}, {}, {}, {}
        for col in X.columns:
            values = X[col]
            if self._is_categorical(X, col):
                share = values.astype(object).value_counts(normalize=True)
                kept = sorted(str(v) for v in share.index[share >= self.rare_share])
                labels = kept + ([OTHER] if (share < self.rare_share).any() else [])
                groups = {
                    lvl: labels.index(str(lvl) if str(lvl) in kept else OTHER)
                    for lvl in share.index
                }
                if OTHER in labels:
                    groups.setdefault(OTHER, labels.index(OTHER))
                self.bins_[col] = {"kind": "categorical", "groups": groups, "labels": labels}
            else:
                edges = _numeric_bins(
                    values.to_numpy(dtype=float), y, self.max_bins, self.min_bin_share
                )
                bounds = np.concatenate([[-np.inf], edges, [np.inf]])
                labels = [f"({lo:g}, {hi:g}]" for lo, hi in pairwise(bounds)]
                self.bins_[col] = {"kind": "numeric", "edges": edges, "labels": labels}

            idx = self._bin_index(col, values)
            n = len(self.bins_[col]["labels"])
            seen = idx >= 0
            counts = np.bincount(idx[seen], minlength=n)
            bad = np.bincount(idx[seen], weights=y[seen], minlength=n)
            good = counts - bad
            woe, iv_parts = _woe_iv(good, bad)
            self.woe_[col] = woe
            self.iv_[col] = float(iv_parts.sum())
            self.bin_tables_[col] = pd.DataFrame(
                {
                    "bin": self.bins_[col]["labels"],
                    "count": counts.astype(int),
                    "defaults": bad.astype(int),
                    "default_rate": bad / np.maximum(counts, 1),
                    "woe": woe,
                    "iv": iv_parts,
                }
            )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X)
        out = {}
        for col in self.feature_names_in_:
            idx = self._bin_index(col, X[col])
            woe = self.woe_[col]
            out[col] = np.where(idx >= 0, woe[np.clip(idx, 0, len(woe) - 1)], 0.0)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_in_, dtype=object)

    def iv_table(self) -> pd.DataFrame:
        """Features ranked by IV, with the bin count and the usual strength reading."""
        table = pd.DataFrame(
            {
                "feature": list(self.iv_),
                "iv": list(self.iv_.values()),
                "n_bins": [len(self.bins_[c]["labels"]) for c in self.iv_],
            }
        )
        table["strength"] = table["iv"].map(iv_strength)
        return table.sort_values("iv", ascending=False, ignore_index=True)


def information_value(X: pd.DataFrame, y, **binner_kwargs) -> pd.DataFrame:
    """IV table for every column of X."""
    return WoEBinner(**binner_kwargs).fit(X, y).iv_table()


def make_scorecard(categorical: list[str] | None = None, C: float = 1.0) -> Pipeline:
    """WoE-binned logistic regression: the classic bank scorecard.

    Steps are named ``preprocessor`` and ``model`` like the other pipelines in
    ``credit_risk.models``, so margin, calibration and explanation code treat
    every candidate model the same way.
    """
    return Pipeline(
        [
            ("preprocessor", WoEBinner(categorical=categorical)),
            ("model", LogisticRegression(C=C, max_iter=2000)),
        ]
    )
