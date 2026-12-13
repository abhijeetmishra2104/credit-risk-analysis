"""Outcome audit by group: approval rates, equal opportunity and adverse impact.

Run it on attributes the model does not use as well as on those it does:
a dropped attribute can still be reflected in outcomes through other features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FOUR_FIFTHS = 0.8  # adverse impact ratio below this is flagged (EEOC four-fifths rule)
AGE_BANDS = [(-np.inf, 25, "<25"), (25, 40, "25-39"), (40, 62, "40-61"), (62, np.inf, "62+")]


def age_band(age) -> pd.Series:
    """Age bands <25, 25-39, 40-61, 62+ (62+ is Regulation B's elderly threshold)."""
    edges = [AGE_BANDS[0][0]] + [hi for _, hi, _ in AGE_BANDS]
    labels = [label for *_, label in AGE_BANDS]
    return pd.cut(pd.Series(age), bins=edges, labels=labels, right=False)


def group_report(groups, y, approved) -> pd.DataFrame:
    """Per group: count, actual default rate, approval rate, the share of good
    (non-default) applicants approved ("equal opportunity" true-positive rate)
    and the default rate among approved applicants."""
    frame = pd.DataFrame(
        {
            "group": pd.Series(groups).reset_index(drop=True),  # keeps categorical order
            "y": np.asarray(y, dtype=float),
            "approved": np.asarray(approved, dtype=bool),
        }
    )

    def summarise(g: pd.DataFrame) -> pd.Series:
        g_good = g["y"] == 0
        approved_rows = g.loc[g["approved"], "y"]
        return pd.Series(
            {
                "count": len(g),
                "default_rate": g["y"].mean(),
                "approval_rate": g["approved"].mean(),
                "good_approval_rate": g.loc[g_good, "approved"].mean() if g_good.any() else np.nan,
                "approved_default_rate": approved_rows.mean() if len(approved_rows) else np.nan,
            }
        )

    out = frame.groupby("group", observed=True)[["y", "approved"]].apply(summarise)
    out["count"] = out["count"].astype(int)
    out["approval_ratio_to_best"] = out["approval_rate"] / out["approval_rate"].max()
    return out.reset_index()


def adverse_impact_ratio(report: pd.DataFrame) -> float:
    """Lowest group approval rate divided by the highest."""
    rates = report["approval_rate"]
    return float(rates.min() / rates.max())


def audit(frame: pd.DataFrame, attributes: dict[str, pd.Series], y, approved) -> pd.DataFrame:
    """Group reports for several attributes stacked into one table, with each
    attribute's adverse impact ratio and a four-fifths flag."""
    parts = []
    for name, groups in attributes.items():
        report = group_report(groups, y, approved)
        air = adverse_impact_ratio(report)
        report.insert(0, "attribute", name)
        report["adverse_impact_ratio"] = air
        report["flag_four_fifths"] = air < FOUR_FIFTHS
        parts.append(report)
    return pd.concat(parts, ignore_index=True)
