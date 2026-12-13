"""REST API over the shared prediction path (credit_risk.predict).

    uvicorn credit_risk.api:app --port 8000      # OpenAPI docs at /docs

- ``GET /health``: liveness and the loaded model version.
- ``GET /v1/model-info``: features, risk bands, decision assumptions and test
  metrics, all from the model metadata (never the training data).
- ``POST /v1/assess``: an ``Applicant`` in, an ``AssessmentOut`` out.

Every request is logged as one JSON line (method, path, status, latency);
request bodies and query strings are never logged.

The ``Applicant`` request model is generated from artifacts/feature_schema.json,
the same schema the Streamlit form is built from, so validation rules live in
one place: numbers are bounded by the training range, categories are limited
to the training levels, and unknown fields are rejected. The optional
applicant name is validated but never stored or logged.
"""

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model

from credit_risk.config import Settings, get_settings
from credit_risk.predict import CreditRiskModel, ValidationError
from credit_risk.schema import (
    INT_DTYPES,
    NAME_MAX_LENGTH,
    load_schema,
    validate_applicant_name,
)

log = logging.getLogger("credit_risk.api")

TEST_METRICS = (
    "roc_auc",
    "gini",
    "ks",
    "pr_auc",
    "brier",
    "ece",
    "approval_rate",
    "approved_default_rate",
    "profit_vs_approve_all",
)


def _check_name(name: str | None) -> str | None:
    if name is None:
        return None
    errors = validate_applicant_name(name)
    if errors:
        raise ValueError("; ".join(errors))
    return name.strip()


def _field(feature: dict) -> tuple[Any, Any]:
    """(annotation, Field) for one schema feature."""
    description = f"{feature['label']}. {feature.get('help', '')}".strip()
    if "options" in feature:
        return Literal[tuple(feature["options"])], Field(
            description=description, examples=[feature["default"]]
        )
    kind = int if feature["dtype"] in INT_DTYPES else float
    return kind, Field(
        ge=feature["min"], le=feature["max"], description=description, examples=[feature["default"]]
    )


def applicant_model(schema: dict) -> type[BaseModel]:
    """The request body model, one field per schema feature, extra fields forbidden."""
    fields: dict[str, Any] = {f["name"]: _field(f) for f in schema["features"]}
    fields["applicant_name"] = (
        Annotated[str | None, AfterValidator(_check_name)],
        Field(
            default=None,
            max_length=NAME_MAX_LENGTH,
            description="Optional; validated, never stored or logged.",
        ),
    )
    return create_model("Applicant", __config__=ConfigDict(extra="forbid"), **fields)


class RiskFactor(BaseModel):
    feature: str
    label: str
    value: int | float | str
    contribution: float = Field(description="Raises the calibrated log-odds of default by this")


class AssessmentOut(BaseModel):
    pd: float = Field(description="Calibrated probability of default")
    score: int = Field(description="Risk Score, 300-900, higher is better")
    band: str
    severity: Literal["success", "info", "warning", "error"]
    decision: str
    reasons: list[str] = Field(description="Policy knock-out reasons, empty if none fired")
    top_risk_factors: list[RiskFactor]
    model_version: str


def model_info(model: CreditRiskModel) -> dict[str, Any]:
    meta = model.meta
    test = meta["metrics"]["test"]
    features = [
        {k: f[k] for k in ("name", "label", "dtype", "unit", "min", "max", "options") if k in f}
        for f in model.schema["features"]
    ]
    return {
        "model_version": model.version,
        "trained_at": meta["trained_at"],
        "model_type": meta["model"]["type"],
        "features": features,
        "bands": meta["decision"]["bands"],
        "decision": {
            "threshold_pd": meta["decision"]["threshold_pd"],
            "assumptions": meta["decision"]["assumptions"],
        },
        "score_scaling": meta["score_scaling"],
        "test_metrics": {k: test[k] for k in TEST_METRICS if k in test},
    }


def _configure_logging() -> None:
    """JSON lines on stderr for the request log, unless a handler is already set."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def create_app(settings: Settings | None = None) -> FastAPI:
    """The API for the artifacts in ``settings.artifacts_dir``; the model loads at startup."""
    settings = settings or get_settings()
    artifacts_dir = Path(settings.artifacts_dir)
    Applicant = applicant_model(load_schema(artifacts_dir / "feature_schema.json"))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = CreditRiskModel.load(artifacts_dir)
        yield

    version = json.loads((artifacts_dir / "model_meta.json").read_text())["model_version"]
    app = FastAPI(
        title="Credit Risk Assessment API",
        version=version,
        lifespan=lifespan,
        description="Decision support only: PD, Risk Score, band and reason codes "
        "from a WoE scorecard trained on a public, likely synthetic "
        "dataset.",
    )

    _configure_logging()

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """One structured line per request; never the body or the query string,
        which may carry personal data."""
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            log.info(
                json.dumps(
                    {
                        "event": "request",
                        "method": request.method,
                        "path": request.url.path,
                        "status": status,
                        "latency_ms": round(1000 * (time.perf_counter() - start), 2),
                    }
                )
            )

    def get_model(request: Request) -> CreditRiskModel:
        return request.app.state.model

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        return {"status": "ok", "model_version": get_model(request).version}

    @app.get("/v1/model-info")
    def info(request: Request) -> dict[str, Any]:
        return model_info(get_model(request))

    @app.post("/v1/assess", response_model=AssessmentOut)
    # Applicant is built at runtime, so this module does not use postponed annotations.
    def assess(applicant: Applicant, request: Request) -> dict[str, Any]:  # type: ignore[valid-type]
        inputs = applicant.model_dump(exclude={"applicant_name"})
        try:
            return get_model(request).assess(inputs).to_dict()
        except ValidationError as err:  # the schema-generated model should catch these first
            raise HTTPException(status_code=422, detail=err.errors) from err

    return app


app = create_app()
