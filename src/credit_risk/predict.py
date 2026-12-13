"""The one prediction path: applicant inputs in, a complete credit assessment out.

The Streamlit app and the REST API both call ``CreditRiskModel.assess``, so the
same applicant always gets the same answer:

    validate -> model frame -> margin -> Platt calibration -> PD
    -> Risk Score -> knock-out rules and risk band -> SHAP reason codes
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.artifacts import ARTIFACTS_DIR, ScoringModel, load_model
from credit_risk.explain import top_risk_factors
from credit_risk.policy import band_from_pd, decide
from credit_risk.schema import load_schema, to_model_frame, validate_inputs

N_REASONS = 3  # reason codes reported per applicant


class ValidationError(ValueError):
    """Applicant inputs that cannot be scored; ``errors`` lists every problem."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("invalid applicant inputs:\n- " + "\n- ".join(self.errors))


@dataclass(frozen=True)
class Assessment:
    pd: float  # calibrated probability of default
    score: int  # Risk Score, 300-900, higher is better
    band: str  # risk band of the PD, from the model metadata
    severity: str  # "success" | "info" | "warning" | "error"
    decision: str  # final decision: the band, or a policy knock-out
    reasons: tuple[str, ...]  # policy knock-out reasons, empty if none fired
    top_risk_factors: tuple[dict, ...]  # feature, label, value, contribution (log-odds)
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["reasons"] = list(self.reasons)
        out["top_risk_factors"] = [dict(f) for f in self.top_risk_factors]
        return out


def _native(value: Any) -> Any:
    """NumPy scalars to plain Python, so an Assessment serialises to JSON."""
    return value.item() if hasattr(value, "item") else value


class CreditRiskModel:
    """Scoring model, its feature schema and the lending policy, loaded once."""

    def __init__(self, scoring: ScoringModel, schema: dict):
        if [f["name"] for f in schema["features"]] != scoring.features:
            raise ValueError("feature_schema.json and the model disagree on the features")
        self.scoring = scoring
        self.schema = schema
        self.labels = {f["name"]: f["label"] for f in schema["features"]}

    @classmethod
    def load(cls, artifacts_dir: str | Path = ARTIFACTS_DIR) -> CreditRiskModel:
        artifacts_dir = Path(artifacts_dir)
        return cls(load_model(artifacts_dir), load_schema(artifacts_dir / "feature_schema.json"))

    @property
    def version(self) -> str:
        return self.scoring.version

    @property
    def meta(self) -> dict[str, Any]:
        return self.scoring.meta

    @property
    def features(self) -> list[str]:
        return self.scoring.features

    def validate(self, applicant: Mapping[str, Any]) -> list[str]:
        """Every problem with the inputs; an empty list means they can be scored."""
        return validate_inputs(applicant, self.schema)

    def frame(self, applicant: Mapping[str, Any]) -> pd.DataFrame:
        """The model's one-row input frame; raises ValidationError on bad input."""
        errors = self.validate(applicant)
        if errors:
            raise ValidationError(errors)
        return to_model_frame(applicant, self.schema)

    def explanation(self, applicant: Mapping[str, Any]) -> pd.DataFrame:
        """Per-feature contributions in calibrated log-odds (see explain.explain_one)."""
        return self.scoring.explain(self.frame(applicant))

    def assess(self, applicant: Mapping[str, Any]) -> Assessment:
        row = self.frame(applicant)
        pd_ = float(self.scoring.predict_pd(row)[0])
        decision = decide(applicant, pd_, self.scoring.bands)
        top = top_risk_factors(self.scoring.explain(row), n=N_REASONS)
        factors = tuple(
            {
                "feature": r.feature,
                "label": self.labels[r.feature],
                "value": _native(r.value),
                "contribution": float(r.contribution),
            }
            for r in top.itertuples()
        )
        return Assessment(
            pd=pd_,
            score=round(self.scoring.risk_score(pd_)),
            band=band_from_pd(pd_, self.scoring.bands).band,
            severity=decision.severity,
            decision=decision.label,
            reasons=decision.reasons,
            top_risk_factors=factors,
            model_version=self.version,
        )
