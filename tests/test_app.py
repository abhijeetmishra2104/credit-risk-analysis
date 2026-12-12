"""End-to-end tests of the Streamlit app with streamlit.testing.v1.AppTest."""

import pytest

from conftest import APP_PATH

pytestmark = pytest.mark.slow

APPLICANT = "Test Applicant"


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A fresh app run with its history DB and PDF output inside tmp_path."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.chdir(tmp_path)  # the PDF report is written to the cwd
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not at.exception, at.exception
    return at


def assess(at):
    """Fill in the applicant name and click the Assess button."""
    at.text_input[0].set_value(APPLICANT)
    next(b for b in at.button if "Assess" in b.label).click().run()
    assert not at.exception, at.exception
    return at


def alert_texts(at):
    """Text of every success/info/warning/error box, keyed by box type."""
    return {
        kind: [el.value for el in getattr(at, kind)]
        for kind in ("success", "info", "warning", "error")
    }


def test_default_applicant_not_auto_rejected(app):
    at = assess(app)
    texts = [t for kind in alert_texts(at).values() for t in kind]
    assert texts, "no decision shown"
    assert not any("REJECTED" in t or "Policy" in t for t in texts), texts
    metrics = {m.label: m.value for m in at.metric}
    assert "Default Probability" in metrics


def _float_cases():
    """(feature, mid-range non-integer value) for every float feature in the schema."""
    from credit_risk.schema import load_schema

    cases = [("DTIRatio", 0.35)]
    for f in load_schema()["features"]:
        if f["dtype"].startswith("float") and f["widget"] == "number":
            decimals = len(str(f["step"]).split(".")[1])
            value = round(f["min"] + 0.37 * (f["max"] - f["min"]), decimals)
            assert not float(value).is_integer()
            cases.append((f["name"], value))
    return cases


@pytest.mark.parametrize(("feature", "value"), _float_cases())
def test_fractional_inputs_accepted(app, feature, value):
    widget = app.number_input(key=f"feat_{feature}")
    widget.set_value(value).run()
    stored = app.number_input(key=f"feat_{feature}").value
    assert isinstance(stored, float)
    assert stored == pytest.approx(value)
    assess(app)  # the fractional value reaches the model without error


def set_inputs(at, **values):
    """Set feature widgets by their schema key, then rerun."""
    for name, value in values.items():
        key = f"feat_{name}"
        widget = next((w for w in at.selectbox if w.key == key), None)
        if widget is None:
            widget = at.number_input(key=key)
        widget.set_value(value)
    at.run()
    assert not at.exception, at.exception
    return at


# Loan of 7.5x income breaks MAX_LOAN_TO_INCOME; every other input is the default.
KNOCKOUT_INPUTS = {"Income": 20_000, "LoanAmount": 150_000}


def test_rejection_rendered_as_error(app):
    at = assess(set_inputs(app, **KNOCKOUT_INPUTS))
    texts = alert_texts(at)
    assert any("REJECTED" in t for t in texts["error"]), texts
    assert not any("REJECTED" in t for t in texts["success"]), texts


def test_knockout_reasons_listed(app):
    at = assess(set_inputs(app, **KNOCKOUT_INPUTS))
    shown = " ".join(md.value for md in at.markdown)
    assert "Loan amount is more than 5x annual income" in shown


# Applicants taken from Loan_default.csv whose model score falls in each band
# (scores 850, 700, 600 and 482 under credit_model.pkl); none breaks a knock-out.
BAND_APPLICANTS = {
    "success": ("LOW RISK", dict(
        Age=33, Income=92448, LoanAmount=66282, CreditScore=607, MonthsEmployed=39,
        NumCreditLines=1, InterestRate=11.31, LoanTerm=12, DTIRatio=0.43,
        Education="Bachelor's", EmploymentType="Part-time", MaritalStatus="Divorced",
        HasMortgage="Yes", HasDependents="No", LoanPurpose="Home", HasCoSigner="Yes")),
    "info": ("MEDIUM RISK", dict(
        Age=18, Income=71177, LoanAmount=105908, CreditScore=846, MonthsEmployed=2,
        NumCreditLines=2, InterestRate=20.2, LoanTerm=24, DTIRatio=0.56,
        Education="Bachelor's", EmploymentType="Unemployed", MaritalStatus="Married",
        HasMortgage="Yes", HasDependents="No", LoanPurpose="Auto", HasCoSigner="Yes")),
    "warning": ("HIGH RISK", dict(
        Age=21, Income=60454, LoanAmount=220654, CreditScore=302, MonthsEmployed=17,
        NumCreditLines=4, InterestRate=23.89, LoanTerm=24, DTIRatio=0.61,
        Education="High School", EmploymentType="Full-time", MaritalStatus="Single",
        HasMortgage="Yes", HasDependents="No", LoanPurpose="Other", HasCoSigner="Yes")),
    "error": ("VERY HIGH RISK", dict(
        Age=25, Income=45387, LoanAmount=224410, CreditScore=528, MonthsEmployed=15,
        NumCreditLines=3, InterestRate=20.64, LoanTerm=48, DTIRatio=0.5,
        Education="Bachelor's", EmploymentType="Unemployed", MaritalStatus="Single",
        HasMortgage="No", HasDependents="No", LoanPurpose="Business", HasCoSigner="No")),
}


@pytest.mark.parametrize("severity", list(BAND_APPLICANTS))
def test_decision_box_matches_severity(app, severity):
    band_label, inputs = BAND_APPLICANTS[severity]
    at = assess(set_inputs(app, **inputs))
    texts = alert_texts(at)
    assert any(t.startswith(band_label) for t in texts[severity]), texts
    others = [t for kind, ts in texts.items() if kind != severity for t in ts]
    assert not any("RISK" in t for t in others), texts
