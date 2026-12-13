"""Lending policy: data-checked knock-out rules and score bands."""

import json

import pytest

from credit_risk.policy import (
    KNOCKOUT_LABEL,
    RULES,
    Band,
    Decision,
    Rule,
    band_from_pd,
    band_from_score,
    decide,
    knockouts,
    load_bands,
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
    decision = decide(applicant, pd=0.01, rules=rules)
    assert decision.reasons == ("first reason", "second reason")
    assert decision.severity == "error"
    assert decision.label == KNOCKOUT_LABEL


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


# --- Risk bands (from the model metadata) ------------------------------------------


@pytest.fixture(scope="module")
def bands():
    return load_bands()


def test_bands_come_from_model_metadata(bands):
    from credit_risk.policy import DEFAULT_META_PATH

    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    assert [b.name for b in bands] == [b["name"] for b in meta["decision"]["bands"]]
    t = meta["decision"]["threshold_pd"]
    assert [b.pd_max for b in bands] == pytest.approx([0.5 * t, t, 1.5 * t, 1.0])
    assert [b.severity for b in bands] == ["success", "info", "warning", "error"]


# Hand-made bands so boundary tests do not depend on the trained model.
TOY = (
    Band("Approve – standard pricing", "success", 0.1, 650.0),
    Band("Approve – risk-based pricing", "info", 0.2, 560.0),
    Band("Refer to manual review", "warning", 0.3, 500.0),
    Band("Decline", "error", 1.0, 300.0),
)


@pytest.mark.parametrize(
    ("pd", "severity"),
    [
        (0.0, "success"),
        (0.1, "success"),
        (0.1000001, "info"),
        (0.2, "info"),
        (0.25, "warning"),
        (0.3, "warning"),
        (0.31, "error"),
        (1.0, "error"),
    ],
)
def test_pd_band_boundaries(pd, severity):
    decision = band_from_pd(pd, TOY)
    assert isinstance(decision, Decision)
    assert (decision.severity, decision.reasons) == (severity, ())


@pytest.mark.parametrize(
    ("score", "severity"),
    [
        (900, "success"),
        (650, "success"),
        (649.9, "info"),
        (560, "info"),
        (500, "warning"),
        (499.9, "error"),
        (300, "error"),
    ],
)
def test_score_band_boundaries(score, severity):
    assert band_from_score(score, TOY).severity == severity


def test_labels_are_band_names():
    assert band_from_pd(0.05, TOY).label == "Approve – standard pricing"
    assert band_from_pd(0.9, TOY).label == "Decline"


def test_pd_and_score_bands_agree_on_the_model_scale(bands):
    from credit_risk.policy import DEFAULT_META_PATH
    from credit_risk.scoring import ScoreScale, pd_to_score

    scale = ScoreScale(**json.loads(DEFAULT_META_PATH.read_text())["score_scaling"])
    for pd in [0.01, 0.05, 0.1, 0.12, 0.2, 0.24, 0.3, 0.36, 0.5, 0.9]:
        assert band_from_pd(pd, bands) == band_from_score(float(pd_to_score(pd, scale)), bands)


def test_load_bands_rejects_gaps(tmp_path):
    meta = {
        "decision": {
            "bands": [
                {"name": "a", "severity": "success", "pd_max": 0.2, "score_min": 600},
                {"name": "b", "severity": "error", "pd_max": 0.9, "score_min": 300},
            ]
        }
    }
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ending at 1.0"):
        load_bands(path)


# --- decide -----------------------------------------------------------------------


@pytest.mark.parametrize("pd", [0.05, 0.15, 0.25, 0.6])
def test_decide_without_knockouts_returns_pd_band(applicant, pd):
    assert decide(applicant, pd, TOY) == band_from_pd(pd, TOY)


def test_decide_reads_metadata_bands_by_default(applicant, bands):
    assert decide(applicant, 0.05) == band_from_pd(0.05, bands)


def test_knockout_overrides_a_good_pd(applicant):
    decision = decide({**applicant, "Income": 20_000, "LoanAmount": 150_000}, pd=0.01)
    assert decision.band == "KNOCK-OUT"
    assert decision.severity == "error"
    assert decision.label == KNOCKOUT_LABEL
    assert decision.reasons == (RULES[0].description,)
