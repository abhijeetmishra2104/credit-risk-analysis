"""The PDF report: built in memory, with user input escaped and a safe file name."""

from datetime import UTC, datetime

import pytest

from credit_risk.predict import Assessment
from credit_risk.report import DISCLAIMER, build_pdf, safe_filename

ASSESSMENT = Assessment(
    pd=0.1234,
    score=612,
    band="Approve – risk-based pricing",
    severity="info",
    decision="Approve – risk-based pricing",
    reasons=(),
    top_risk_factors=(
        {"feature": "Income", "label": "Annual income", "value": 21000, "contribution": 0.42},
    ),
    model_version="20261213-abc1234",
)
WHEN = datetime(2026, 12, 13, 9, 30, tzinfo=UTC)


def text_of(name, assessment=ASSESSMENT) -> bytes:
    """Uncompressed PDF with each line's text runs joined (ReportLab writes
    characters such as < > & as separate text-showing operators)."""
    pdf = build_pdf(assessment, name, generated_at=WHEN, compress=False)
    return pdf.replace(b") Tj (", b"")


def test_returns_pdf_bytes_and_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pdf = build_pdf(ASSESSMENT, "../evil")
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert list(tmp_path.iterdir()) == []
    assert not (tmp_path.parent / "evil_credit_report.pdf").exists()


@pytest.mark.parametrize(
    "name", ["<b>x", "A & B <c>", "<font size=80>Big", "a < b", "</para>", "&amp;"]
)
def test_markup_in_the_name_is_printed_literally(name):
    pdf = text_of(name)
    assert pdf.startswith(b"%PDF-")
    # ReportLab writes the unescaped characters back as literal text.
    literal = name.encode().replace(b"(", b"\\(").replace(b")", b"\\)")
    assert literal in pdf


def test_report_carries_version_time_reasons_and_disclaimer():
    knocked_out = Assessment(
        **{
            **ASSESSMENT.__dict__,
            "reasons": ("Loan amount is high",),
            "decision": "Decline – policy knock-out",
            "severity": "error",
        }
    )
    pdf = text_of("Jane Doe", knocked_out)
    for expected in [
        b"20261213-abc1234",
        b"2026-12-13 09:30:00 UTC",
        b"Annual income = 21,000",
        b"Loan amount is high",
        b"Decision support only",
        b"612",
    ]:
        assert expected in pdf, expected
    assert DISCLAIMER.startswith("Decision support only")


def test_report_without_logo_or_risk_factors_builds():
    calm = Assessment(**{**ASSESSMENT.__dict__, "top_risk_factors": ()})
    pdf = build_pdf(calm, "Jane", logo_path=None, compress=False)
    assert b"No input raised the risk" in pdf


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Jane Doe", "Jane_Doe_credit_report.pdf"),
        ("../../etc/passwd", "etc_passwd_credit_report.pdf"),
        ("..\\..\\boot.ini", "boot_ini_credit_report.pdf"),
        ("", "applicant_credit_report.pdf"),
        ("///", "applicant_credit_report.pdf"),
        ("José O'Brien", "Jos_O_Brien_credit_report.pdf"),
        ("x" * 80, "x" * 50 + "_credit_report.pdf"),
    ],
)
def test_safe_filename(name, expected):
    assert safe_filename(name) == expected
    assert "/" not in safe_filename(name) and "\\" not in safe_filename(name)
