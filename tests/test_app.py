"""End-to-end tests of the Streamlit app with streamlit.testing.v1.AppTest."""

import pytest

from conftest import APP_PATH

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
    """Fill in the applicant name, rerun (the button is enabled once the name is
    valid) and click the Assess button."""
    at.text_input[0].set_value(APPLICANT).run()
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
    assert not any("Decline" in t or "knock-out" in t for t in texts), texts
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Probability of default"].endswith("%")
    assert 300 <= int(metrics["Risk Score"]) <= 900


def test_no_bureau_score_name_in_the_app(app):
    at = assess(app)
    shown = " ".join(
        [m.label for m in at.metric]
        + [md.value for md in at.markdown]
        + [c.value for c in at.caption]
    )
    assert "CIBIL" not in shown.upper()


def test_dropped_features_are_not_asked_for(app):
    keys = {w.key for w in list(app.number_input) + list(app.selectbox)}
    for name in ("InterestRate", "MaritalStatus", "HasDependents"):
        assert f"feat_{name}" not in keys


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
    from credit_risk.policy import KNOCKOUT_LABEL

    at = assess(set_inputs(app, **KNOCKOUT_INPUTS))
    texts = alert_texts(at)
    assert KNOCKOUT_LABEL in texts["error"], texts
    assert not any("Decline" in t for t in texts["success"]), texts


def test_knockout_reasons_listed(app):
    at = assess(set_inputs(app, **KNOCKOUT_INPUTS))
    shown = " ".join(md.value for md in at.markdown)
    assert "Loan amount is more than 5x annual income" in shown


# Applicants taken from Loan_default.csv whose calibrated PD falls in each band
# of artifacts/model_meta.json (PD 0.0613, 0.1838, 0.3063 and 0.5039 under the
# WoE scorecard); none breaks a knock-out rule.
BAND_APPLICANTS = {
    "success": (
        "Approve – standard pricing",
        dict(
            Age=41,
            Income=121115,
            LoanAmount=128168,
            CreditScore=821,
            MonthsEmployed=63,
            NumCreditLines=2,
            LoanTerm=24,
            DTIRatio=0.7,
            Education="PhD",
            EmploymentType="Full-time",
            HasMortgage="No",
            LoanPurpose="Auto",
            HasCoSigner="No",
        ),
    ),
    "info": (
        "Approve – risk-based pricing",
        dict(
            Age=39,
            Income=40171,
            LoanAmount=79073,
            CreditScore=610,
            MonthsEmployed=34,
            NumCreditLines=1,
            LoanTerm=48,
            DTIRatio=0.32,
            Education="High School",
            EmploymentType="Unemployed",
            HasMortgage="No",
            LoanPurpose="Home",
            HasCoSigner="No",
        ),
    ),
    "warning": (
        "Refer to manual review",
        dict(
            Age=20,
            Income=31560,
            LoanAmount=87526,
            CreditScore=642,
            MonthsEmployed=42,
            NumCreditLines=4,
            LoanTerm=60,
            DTIRatio=0.45,
            Education="Bachelor's",
            EmploymentType="Self-employed",
            HasMortgage="No",
            LoanPurpose="Business",
            HasCoSigner="Yes",
        ),
    ),
    "error": (
        "Decline",
        dict(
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
        ),
    ),
}


@pytest.mark.parametrize("severity", list(BAND_APPLICANTS))
def test_decision_box_matches_severity(app, severity):
    band_label, inputs = BAND_APPLICANTS[severity]
    at = assess(set_inputs(app, **inputs))
    texts = alert_texts(at)
    assert band_label in texts[severity], texts
    band_names = {label for label, _ in BAND_APPLICANTS.values()}
    others = [t for kind, ts in texts.items() if kind != severity for t in ts]
    assert not any(t in band_names for t in others), texts


def test_reason_codes_listed_for_a_declined_applicant(app):
    from credit_risk.schema import load_schema

    _, inputs = BAND_APPLICANTS["error"]
    at = assess(set_inputs(app, **inputs))
    shown = "\n".join(md.value for md in at.markdown)
    assert "Main factors that raised the risk" in shown
    reasons = [line for line in shown.splitlines() if line[:2] in ("1.", "2.", "3.")]
    assert len(reasons) == 3, shown
    labels = [f["label"] for f in load_schema()["features"]]
    assert all(any(line[3:].startswith(label) for label in labels) for line in reasons), reasons


def test_app_does_not_read_the_training_data():
    assert "Loan_default.csv" not in APP_PATH.read_text(encoding="utf-8")


def test_app_does_not_read_training_csv(tmp_path, monkeypatch):
    """Run the app and an assessment with pandas.read_csv refusing the training file."""
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    real_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if "Loan_default" in str(path):
            raise AssertionError(f"the app read the training data: {path}")
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.chdir(tmp_path)
    at = assess(AppTest.from_file(str(APP_PATH), default_timeout=120).run())
    assert not at.exception, at.exception
    assert at.metric, "no assessment shown"


def test_report_download_is_built_in_memory(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.chdir(work)
    at = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    at.text_input[0].set_value("Jane O'Brien-Smith").run()
    next(b for b in at.button if "Assess" in b.label).click().run()
    assert not at.exception, at.exception
    downloads = at.get("download_button")
    assert len(downloads) == 1
    assert downloads[0].proto.label.endswith("Download Credit Report")
    assert list(work.iterdir()) == []  # nothing written next to the app's cwd
    assert sorted(p.name for p in tmp_path.iterdir()) == ["history.db", "work"]


@pytest.mark.parametrize("name", ["", " ", "<b>x", "../evil"])
def test_invalid_name_blocks_the_assessment(app, name):
    from streamlit.testing.v1.errors import AppTestError

    app.text_input[0].set_value(name).run()
    assert not app.exception, app.exception
    button = next(b for b in app.button if "Assess" in b.label)
    assert button.disabled
    with pytest.raises(AppTestError, match="disabled"):
        button.click()
    assert not app.metric, "assessment ran without a valid applicant name"
    if name.strip():
        assert any("only letters" in e.value for e in app.error)


def test_valid_name_enables_the_assessment(app):
    app.text_input[0].set_value("  Ada Lovelace ").run()
    assert not next(b for b in app.button if "Assess" in b.label).disabled
    assert not app.error


def test_history_is_scoped_to_the_session(tmp_path, monkeypatch):
    """Session B, sharing the database with session A, does not see A's applicant."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "shared.db"))
    monkeypatch.chdir(tmp_path)
    session_a = assess(AppTest.from_file(str(APP_PATH), default_timeout=120).run())
    assert APPLICANT in session_a.dataframe[0].value["applicant_name"].tolist()

    session_b = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert session_b.dataframe[0].value.empty
    assert len(session_b.dataframe) == 1  # no admin table


def test_admin_view_shows_every_session(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "shared.db"))
    monkeypatch.chdir(tmp_path)
    assess(AppTest.from_file(str(APP_PATH), default_timeout=120).run())
    monkeypatch.setenv("SHOW_ALL_HISTORY", "true")
    admin = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert admin.dataframe[0].value.empty  # own session: nothing yet
    assert APPLICANT in admin.dataframe[1].value["applicant_name"].tolist()


def test_title_names_the_app(app):
    assert app.title[0].value == "🏦 Credit Risk Assessment"
    assert "Industrial" not in APP_PATH.read_text(encoding="utf-8")
