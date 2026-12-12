"""Lending policy: knock-out rules applied before the model's risk band.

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

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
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
    band: str  # a band name from the model metadata, or "KNOCK-OUT"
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

# Risk bands come from the model metadata (artifacts/model_meta.json): they are
# set in PD space as multiples of the cost-based approval threshold, with the
# equivalent Risk Score cut-offs, by notebooks/02_modeling.
DEFAULT_META_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model_meta.json"
KNOCKOUT_LABEL = "Decline – policy knock-out"


@dataclass(frozen=True)
class Band:
    name: str
    severity: str
    pd_max: float  # a PD belongs to the first band whose pd_max it does not exceed
    score_min: float  # equivalently, the first band whose score_min the score reaches


def load_bands(meta_path: str | Path = DEFAULT_META_PATH) -> tuple[Band, ...]:
    """Bands from the model metadata, best first; checks they cover PD (0, 1]."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    bands = tuple(Band(b["name"], b["severity"], float(b["pd_max"]), float(b["score_min"]))
                  for b in meta["decision"]["bands"])
    edges = [b.pd_max for b in bands]
    if not bands or edges != sorted(edges) or edges[-1] != 1.0:
        raise ValueError(f"bands must have increasing pd_max ending at 1.0: {edges}")
    return bands


def _band_decision(band: Band) -> Decision:
    return Decision(band=band.name, label=band.name, severity=band.severity)


def band_from_pd(pd: float, bands: Sequence[Band]) -> Decision:
    """The band for a calibrated probability of default."""
    for band in bands:
        if pd <= band.pd_max:
            return _band_decision(band)
    return _band_decision(bands[-1])


def band_from_score(score: float, bands: Sequence[Band]) -> Decision:
    """The band for a Risk Score (higher is better)."""
    for band in bands:
        if score >= band.score_min:
            return _band_decision(band)
    return _band_decision(bands[-1])


def knockouts(inputs: Inputs, rules: Sequence[Rule] = RULES) -> list[Rule]:
    """The rules this application breaks, in rule order."""
    return [rule for rule in rules if rule.predicate(inputs)]


def decide(inputs: Inputs, pd: float, bands: Sequence[Band] | None = None,
           rules: Sequence[Rule] = RULES) -> Decision:
    """Final decision: any knock-out declines with its reasons, otherwise the PD's band.

    ``bands`` defaults to those in the model metadata.
    """
    broken = knockouts(inputs, rules)
    if broken:
        return Decision(
            band="KNOCK-OUT",
            label=KNOCKOUT_LABEL,
            severity="error",
            reasons=tuple(rule.description for rule in broken),
        )
    return band_from_pd(pd, load_bands() if bands is None else bands)
