"""The downloadable credit report: a PDF built in memory, never written to disk.

Every user-supplied string is XML-escaped before it reaches ReportLab, whose
Paragraph text is a small markup language: an unescaped ``<b>`` or ``&`` in a
name would be interpreted as markup or crash the build.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

from credit_risk.config import LOGO_PATH
from credit_risk.predict import Assessment

DISCLAIMER = (
    "Decision support only. This report is produced by a statistical model trained on a "
    "public, likely synthetic dataset and must not be used as the sole basis for a lending "
    "decision."
)
MAX_NAME_IN_FILE = 50


def safe_filename(applicant_name: str) -> str:
    """A download name that cannot carry a path: only [A-Za-z0-9_-], at most 50 chars."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", applicant_name).strip("_")[:MAX_NAME_IN_FILE]
    return f"{stem or 'applicant'}_credit_report.pdf"


def format_value(value) -> str:
    """A feature value for people: thousands separators, two decimals for floats."""
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def build_pdf(
    assessment: Assessment,
    applicant_name: str,
    *,
    generated_at: datetime | None = None,
    logo_path: Path | None = LOGO_PATH,
    compress: bool = True,
) -> bytes:
    """The report as PDF bytes. ``compress=False`` leaves the text searchable (tests)."""
    generated_at = generated_at or datetime.now(UTC)
    styles = getSampleStyleSheet()
    normal = styles["Normal"]

    def para(text: str, style=normal) -> Paragraph:
        return Paragraph(text, style)

    content = []
    if logo_path is not None and Path(logo_path).exists():
        content.append(Image(str(logo_path), width=120, height=60))
    content += [
        para("<b>CREDIT RISK ASSESSMENT REPORT</b>", styles["Title"]),
        para(f"Applicant name: {escape(applicant_name)}"),
        para(f"Probability of default (calibrated): {assessment.pd:.1%}"),
        para(f"Risk Score: {assessment.score} (300–900, higher is better)"),
        para(f"Risk band: {escape(assessment.band)}"),
        para(f"Final decision: <b>{escape(assessment.decision)}</b>"),
    ]
    if assessment.reasons:
        content.append(para("<b>Policy knock-out reasons</b>"))
        content += [para(f"• {escape(reason)}") for reason in assessment.reasons]
    content.append(para("<b>Main factors that raised the risk</b>"))
    if assessment.top_risk_factors:
        content += [
            para(
                f"{i}. {escape(f['label'])} = {escape(format_value(f['value']))} "
                f"(+{f['contribution']:.2f} log-odds)"
            )
            for i, f in enumerate(assessment.top_risk_factors, 1)
        ]
    else:
        content.append(para("No input raised the risk above the average applicant."))
    content += [
        Spacer(1, 12),
        para(f"Model version: {escape(assessment.model_version)}"),
        para(f"Generated: {generated_at:%Y-%m-%d %H:%M:%S %Z}"),
        Spacer(1, 12),
        para(escape(DISCLAIMER), styles["Italic"]),
    ]

    buffer = BytesIO()
    SimpleDocTemplate(
        buffer, pagesize=A4, pageCompression=int(compress), title="Credit risk assessment report"
    ).build(content)
    return buffer.getvalue()
