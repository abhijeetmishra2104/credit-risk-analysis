"""Lending policy: knock-out rules applied before the model's score band.

A knock-out rule rejects an application whatever the model says. Each rule
here was checked against Loan_default.csv (255,347 rows, 11.61% default rate)
and kept only if applicants it rejects default at least 1.2x as often as
average while it rejects no more than 30% of applicants. The numbers are in
each rule's rationale.

Candidates evaluated and dropped (same data, same criteria):
- MIN_CREDIT_SCORE, CreditScore < 500: fires for 36.43% of applicants, whose
  default rate is 12.77% (1.10x). Too broad and too weak.
- MAX_DTI, DTIRatio > 0.60: fires for 36.94%, default rate 12.22% (1.05x).
  Too broad and too weak.
The old "multiple past defaults" rule read a column the data does not have,
so it could never fire; it was removed with no substitute.

Rules read input keys directly, so a missing feature raises KeyError rather
than silently passing the rule.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Inputs = Mapping[str, Any]

MAX_LOAN_TO_INCOME = 5  # loan amount may be at most this multiple of annual income


@dataclass(frozen=True)
class Rule:
    id: str
    description: str  # shown to the user when the rule fires
    predicate: Callable[[Inputs], bool]  # True means the application is knocked out
    rationale: str  # evidence for keeping the rule


@dataclass(frozen=True)
class Decision:
    band: str  # "LOW" | "MEDIUM" | "HIGH" | "VERY HIGH" | "KNOCK-OUT"
    label: str
    severity: str  # Streamlit alert to show it with: "success" | "info" | "warning" | "error"
    reasons: tuple[str, ...] = ()


RULES: tuple[Rule, ...] = (
    Rule(
        id="MAX_LOAN_TO_INCOME",
        description=f"Loan amount is more than {MAX_LOAN_TO_INCOME}x annual income",
        predicate=lambda x: x["LoanAmount"] > MAX_LOAN_TO_INCOME * x["Income"],
        rationale=(
            "On Loan_default.csv it fires for 9.25% of applicants (23,610 of 255,347), "
            "whose default rate is 26.55% against 11.61% overall (2.29x); "
            "10.09% for everyone else."
        ),
    ),
)

# Score bands: (minimum score, band, label, severity), highest first.
# Cut-offs are unchanged from the original app.
BANDS: tuple[tuple[int, str, str, str], ...] = (
    (750, "LOW", "LOW RISK – APPROVED", "success"),
    (650, "MEDIUM", "MEDIUM RISK – HIGH INTEREST", "info"),
    (550, "HIGH", "HIGH RISK – LOW LIMIT", "warning"),
)
LOWEST_BAND = Decision("VERY HIGH", "VERY HIGH RISK – REJECTED", "error")
KNOCKOUT_LABEL = "VERY HIGH RISK – REJECTED (Policy knock-out)"


def knockouts(inputs: Inputs, rules: Sequence[Rule] = RULES) -> list[Rule]:
    """The rules this application breaks, in rule order."""
    return [rule for rule in rules if rule.predicate(inputs)]


def band_from_score(score: int) -> Decision:
    for minimum, band, label, severity in BANDS:
        if score >= minimum:
            return Decision(band, label, severity)
    return LOWEST_BAND


def decide(inputs: Inputs, score: int, rules: Sequence[Rule] = RULES) -> Decision:
    """Final decision: any knock-out rejects with its reasons, otherwise the score band."""
    broken = knockouts(inputs, rules)
    if broken:
        return Decision(
            band="KNOCK-OUT",
            label=KNOCKOUT_LABEL,
            severity="error",
            reasons=tuple(rule.description for rule in broken),
        )
    return band_from_score(score)
