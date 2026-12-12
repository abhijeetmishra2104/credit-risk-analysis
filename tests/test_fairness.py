"""Group outcome report and adverse impact ratio on hand-made data."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.fairness import adverse_impact_ratio, age_band, audit, group_report

# Group A: 4 applicants, 3 approved; group B: 4 applicants, 1 approved.
GROUPS = ["A", "A", "A", "A", "B", "B", "B", "B"]
Y = [0, 0, 1, 0, 0, 1, 1, 0]
APPROVED = [1, 1, 1, 0, 1, 0, 0, 0]


@pytest.fixture
def report():
    return group_report(GROUPS, Y, APPROVED).set_index("group")


def test_group_counts_and_default_rates(report):
    assert report.loc["A", "count"] == 4 and report.loc["B", "count"] == 4
    assert report.loc["A", "default_rate"] == pytest.approx(1 / 4)
    assert report.loc["B", "default_rate"] == pytest.approx(2 / 4)


def test_group_approval_rates(report):
    assert report.loc["A", "approval_rate"] == pytest.approx(3 / 4)
    assert report.loc["B", "approval_rate"] == pytest.approx(1 / 4)


def test_equal_opportunity_rate_counts_only_good_applicants(report):
    # A's good applicants: rows 0, 1, 3 -> 2 of 3 approved; B's: rows 4, 7 -> 1 of 2
    assert report.loc["A", "good_approval_rate"] == pytest.approx(2 / 3)
    assert report.loc["B", "good_approval_rate"] == pytest.approx(1 / 2)


def test_default_rate_among_approved(report):
    assert report.loc["A", "approved_default_rate"] == pytest.approx(1 / 3)
    assert report.loc["B", "approved_default_rate"] == pytest.approx(0.0)


def test_adverse_impact_ratio_is_lowest_over_highest(report):
    assert adverse_impact_ratio(report.reset_index()) == pytest.approx((1 / 4) / (3 / 4))


def test_audit_flags_ratio_below_four_fifths():
    attrs = {"g": pd.Series(GROUPS), "all_same": pd.Series(["x"] * 8)}
    table = audit(pd.DataFrame(index=range(8)), attrs, Y, APPROVED)
    flags = table.groupby("attribute")["flag_four_fifths"].first()
    assert bool(flags["g"]) is True
    assert bool(flags["all_same"]) is False


@pytest.mark.parametrize(("age", "band"), [(18, "<25"), (24, "<25"), (25, "25-39"),
                                           (39, "25-39"), (40, "40-61"), (61, "40-61"),
                                           (62, "62+"), (69, "62+")])
def test_age_bands(age, band):
    assert str(age_band(np.array([age]))[0]) == band


def test_categorical_groups_keep_their_order():
    bands = age_band(np.array([70, 30, 20, 50, 20, 65]))
    report = group_report(bands, [0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1])
    assert list(report["group"].astype(str)) == ["<25", "25-39", "40-61", "62+"]
