"""Lending policy: data-checked knock-out rules and score bands."""

import pytest

from credit_risk.policy import (
    RULES,
    Decision,
    Rule,
    band_from_score,
    decide,
    knockouts,
)
from credit_risk.schema import defaults, load_schema

OVERALL_DEFAULT_RATE = 0.1161


@pytest.fixture(scope="module")
def applicant():
    """The schema's typical applicant (triggers no knock-out)."""
    return defaults(load_schema())


# --- Rule set ---------------------------------------------------------------------

def test_only_data_supported_rules_are_kept():
    assert [r.id for r in RULES] == ["MAX_LOAN_TO_INCOME"]


def test_every_rule_documents_its_evidence():
    for rule in RULES:
        assert rule.description and rule.rationale
        assert "%" in rule.rationale and "default rate" in rule.rationale


# Inputs just inside and just past each kept rule's threshold.
BOUNDARIES = {
    "MAX_LOAN_TO_INCOME": (
        {"Income": 40_000, "LoanAmount": 200_000},  # exactly 5x income: allowed
        {"Income": 40_000, "LoanAmount": 200_001},  # just over 5x income: knocked out
    ),
}


def test_every_rule_has_boundary_cases():
    assert set(BOUNDARIES) == {r.id for r in RULES}


@pytest.mark.parametrize("rule_id", sorted(BOUNDARIES))
def test_rule_fires_just_past_threshold_not_inside(applicant, rule_id):
    inside, past = BOUNDARIES[rule_id]
    assert rule_id not in [r.id for r in knockouts({**applicant, **inside})]
    assert rule_id in [r.id for r in knockouts({**applicant, **past})]


def test_default_applicant_has_no_knockouts(applicant):
    assert knockouts(applicant) == []


def test_missing_key_raises_instead_of_passing(applicant):
    inputs = dict(applicant)
    del inputs["Income"]
    with pytest.raises(KeyError):
        knockouts(inputs)


def test_all_triggered_reasons_are_reported(applicant):
    rules = (
        Rule("A", "first reason", lambda x: True, "test"),
        Rule("B", "never fires", lambda x: False, "test"),
        Rule("C", "second reason", lambda x: True, "test"),
    )
    decision = decide(applicant, score=850, rules=rules)
    assert decision.reasons == ("first reason", "second reason")
    assert decision.severity == "error"
    assert "REJECTED" in decision.label


@pytest.mark.slow
@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.id)
def test_rule_is_supported_by_training_data(training_df, rule):
    """Kept only if triggered default rate >= 1.2x overall and it fires for <= 30%."""
    fired = training_df.apply(lambda row: rule.predicate(row.to_dict()), axis=1)
    share = fired.mean()
    rate = training_df.loc[fired, "Default"].mean()
    overall = training_df["Default"].mean()
    assert overall == pytest.approx(OVERALL_DEFAULT_RATE, abs=1e-4)
    assert rate >= 1.2 * overall
    assert share <= 0.30
    assert f"{share:.2%}" in rule.rationale and f"{rate:.2%}" in rule.rationale


# --- Score bands ------------------------------------------------------------------

@pytest.mark.parametrize(
    ("score", "band", "severity"),
    [
        (300, "VERY HIGH", "error"),
        (549, "VERY HIGH", "error"),
        (550, "HIGH", "warning"),
        (649, "HIGH", "warning"),
        (650, "MEDIUM", "info"),
        (749, "MEDIUM", "info"),
        (750, "LOW", "success"),
        (900, "LOW", "success"),
    ],
)
def test_band_boundaries(score, band, severity):
    decision = band_from_score(score)
    assert isinstance(decision, Decision)
    assert (decision.band, decision.severity, decision.reasons) == (band, severity, ())


def test_band_labels_unchanged():
    assert band_from_score(750).label == "LOW RISK – APPROVED"
    assert band_from_score(650).label == "MEDIUM RISK – HIGH INTEREST"
    assert band_from_score(550).label == "HIGH RISK – LOW LIMIT"
    assert band_from_score(549).label == "VERY HIGH RISK – REJECTED"


# --- decide -----------------------------------------------------------------------

@pytest.mark.parametrize("score", [549, 600, 700, 800])
def test_decide_without_knockouts_returns_score_band(applicant, score):
    assert decide(applicant, score) == band_from_score(score)


def test_knockout_overrides_a_good_score(applicant):
    decision = decide({**applicant, "Income": 20_000, "LoanAmount": 150_000}, score=880)
    assert decision.band == "KNOCK-OUT"
    assert decision.severity == "error"
    assert "REJECTED" in decision.label
    assert decision.reasons == (RULES[0].description,)
