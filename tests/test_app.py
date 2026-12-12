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
