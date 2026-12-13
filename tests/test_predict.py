"""CreditRiskModel.assess: the prediction path shared by the app and the API."""

import json

import joblib
import numpy as np
import pytest
from scipy.special import logit

from conftest import ROOT
from credit_risk.models import margin
from credit_risk.policy import KNOCKOUT_LABEL
from credit_risk.predict import Assessment, CreditRiskModel, ValidationError
from credit_risk.schema import defaults, to_model_frame
from credit_risk.scoring import PlattCalibrator

ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def model():
    return CreditRiskModel.load(ARTIFACTS)


@pytest.fixture(scope="module")
def applicant(model):
    return defaults(model.schema)


def test_default_applicant_gets_a_complete_assessment(model, applicant):
    a = model.assess(applicant)
    assert isinstance(a, Assessment)
    assert 0 < a.pd < 1
    assert 300 <= a.score <= 900 and isinstance(a.score, int)
    assert a.band in {b.name for b in model.scoring.bands}
    assert a.decision == a.band and a.reasons == ()
    assert a.severity in {"success", "info", "warning", "error"}
    assert a.model_version == model.meta["model_version"]


def test_bad_input_lists_every_problem(model, applicant):
    bad = {**applicant, "Age": 5, "Education": "Kindergarten", "Bogus": 1}
    del bad["Income"]
    with pytest.raises(ValidationError) as info:
        model.assess(bad)
    errors = info.value.errors
    assert len(errors) == 4, errors
    for name in ("Age", "Education", "Bogus", "Income"):
        assert any(e.startswith(name) for e in errors), (name, errors)
    assert isinstance(info.value, ValueError)


def test_pd_matches_pipeline_and_calibrator_by_hand(model, applicant):
    pipeline = joblib.load(ARTIFACTS / "model.joblib")
    meta = json.loads((ARTIFACTS / "model_meta.json").read_text(encoding="utf-8"))
    row = to_model_frame(applicant, model.schema)
    expected = PlattCalibrator.from_dict(meta["calibration"]).predict(margin(pipeline, row))[0]
    assert model.assess(applicant).pd == pytest.approx(expected, abs=1e-12)


# Declined applicant from the app tests: several inputs raise the risk.
RISKY = dict(
    Age=26,
    Income=22443,
    LoanAmount=106106,
    CreditScore=302,
    MonthsEmployed=12,
    NumCreditLines=1,
    LoanTerm=24,
    DTIRatio=0.87,
    Education="Master's",
    EmploymentType="Part-time",
    HasMortgage="No",
    LoanPurpose="Education",
    HasCoSigner="No",
)


def test_top_risk_factors_are_sorted_and_positive(model):
    factors = model.assess(RISKY).top_risk_factors
    assert len(factors) == 3
    contributions = [f["contribution"] for f in factors]
    assert contributions == sorted(contributions, reverse=True)
    assert all(c > 0 for c in contributions)
    assert set(factors[0]) == {"feature", "label", "value", "contribution"}
    assert all(f["label"] == model.labels[f["feature"]] for f in factors)


def test_knockout_overrides_the_band(model, applicant):
    a = model.assess({**applicant, "Income": 20_000, "LoanAmount": 150_000})
    assert a.decision == KNOCKOUT_LABEL and a.severity == "error"
    assert a.reasons == ("Loan amount is more than 5x annual income",)
    assert a.band in {b.name for b in model.scoring.bands}


def test_explanation_adds_up_to_the_pd(model):
    table = model.explanation(RISKY)
    total = table.attrs["base_value"] + table["contribution"].sum()
    assert total == pytest.approx(logit(model.assess(RISKY).pd), abs=1e-9)


def test_assessment_serialises_to_json(model):
    out = json.loads(json.dumps(model.assess(RISKY).to_dict()))
    assert out["top_risk_factors"][0]["value"] in RISKY.values()
    assert isinstance(out["reasons"], list)


def test_schema_and_model_must_agree(model):
    schema = {**model.schema, "features": model.schema["features"][:-1]}
    with pytest.raises(ValueError, match="disagree"):
        CreditRiskModel(model.scoring, schema)


def test_same_applicant_same_answer(model, applicant):
    a, b = model.assess(applicant), model.assess(dict(applicant))
    assert a == b
    assert np.isfinite(a.pd)
