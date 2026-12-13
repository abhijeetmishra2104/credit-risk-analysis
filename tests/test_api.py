"""The REST API: schema-generated validation and the shared prediction path."""

import pytest
from fastapi.testclient import TestClient

from conftest import ROOT
from credit_risk.api import applicant_model, create_app
from credit_risk.config import Settings
from credit_risk.predict import CreditRiskModel
from credit_risk.schema import defaults

ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def model():
    return CreditRiskModel.load(ARTIFACTS)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Settings(artifacts_dir=ARTIFACTS))) as c:  # runs the lifespan
        yield c


@pytest.fixture(scope="module")
def applicant(model):
    return defaults(model.schema)


def error_fields(response):
    return {tuple(e["loc"][1:]) for e in response.json()["detail"]}


def test_assess_defaults_matches_the_shared_prediction_path(client, model, applicant):
    response = client.post("/v1/assess", json=applicant)
    assert response.status_code == 200, response.text
    body = response.json()
    expected = model.assess(applicant)
    assert body["pd"] == pytest.approx(expected.pd, abs=1e-12)
    assert (body["score"], body["band"], body["decision"]) == (
        expected.score,
        expected.band,
        expected.decision,
    )
    assert body["model_version"] == model.version
    assert body["reasons"] == []


def test_assess_knockout_returns_reasons_and_risk_factors(client, applicant):
    body = client.post(
        "/v1/assess", json={**applicant, "Income": 20_000, "LoanAmount": 150_000}
    ).json()
    assert body["severity"] == "error"
    assert body["reasons"] == ["Loan amount is more than 5x annual income"]
    assert body["top_risk_factors"] and {"feature", "label", "value", "contribution"} <= set(
        body["top_risk_factors"][0]
    )


def test_out_of_range_value_names_the_field(client, applicant):
    response = client.post("/v1/assess", json={**applicant, "Age": 5})
    assert response.status_code == 422
    assert error_fields(response) == {("Age",)}


def test_unknown_category_is_rejected(client, applicant):
    response = client.post("/v1/assess", json={**applicant, "Education": "Kindergarten"})
    assert response.status_code == 422
    assert error_fields(response) == {("Education",)}


def test_extra_field_is_rejected(client, applicant):
    response = client.post("/v1/assess", json={**applicant, "InterestRate": 12.5})
    assert response.status_code == 422
    assert error_fields(response) == {("InterestRate",)}


def test_missing_field_is_rejected(client, applicant):
    body = {k: v for k, v in applicant.items() if k != "CreditScore"}
    response = client.post("/v1/assess", json=body)
    assert response.status_code == 422
    assert error_fields(response) == {("CreditScore",)}


def test_applicant_name_is_optional_and_validated(client, applicant):
    assert (
        client.post("/v1/assess", json={**applicant, "applicant_name": "Ada Lovelace"}).status_code
        == 200
    )
    response = client.post("/v1/assess", json={**applicant, "applicant_name": "<b>x"})
    assert response.status_code == 422
    assert error_fields(response) == {("applicant_name",)}


def test_health(client, model):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": model.version}


def test_model_info_comes_from_the_metadata(client, model):
    response = client.get("/v1/model-info")
    assert response.status_code == 200
    info = response.json()
    assert info["model_version"] == model.version
    assert [f["name"] for f in info["features"]] == model.features
    assert [b["name"] for b in info["bands"]] == [b.name for b in model.scoring.bands]
    assert info["decision"]["threshold_pd"] == model.meta["decision"]["threshold_pd"]
    assert info["test_metrics"]["roc_auc"] == model.meta["metrics"]["test"]["roc_auc"]


def test_openapi_documents_the_generated_request_model(client):
    spec = client.get("/openapi.json").json()
    applicant = spec["components"]["schemas"]["Applicant"]
    assert applicant["additionalProperties"] is False
    assert applicant["properties"]["Age"]["minimum"] == 18
    assert "Education" in applicant["required"] and "applicant_name" not in applicant["required"]


def test_request_model_follows_the_schema(model):
    Applicant = applicant_model(model.schema)
    numeric = next(f for f in model.schema["features"] if f["widget"] == "number")
    props = Applicant.model_json_schema()["properties"][numeric["name"]]
    assert (props["minimum"], props["maximum"]) == (numeric["min"], numeric["max"])


def request_logs(caplog):
    import json

    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "credit_risk.api"]


def test_requests_are_logged_without_bodies(client, applicant, caplog):
    caplog.set_level("INFO", logger="credit_risk.api")
    secret = {**applicant, "Income": 123_457, "applicant_name": "Zebedee Quixote"}
    client.post("/v1/assess", json=secret)
    client.post("/v1/assess?ssn=999-12-3456", json={**secret, "Age": 5})
    logs = request_logs(caplog)
    assert [(e["method"], e["path"], e["status"]) for e in logs] == [
        ("POST", "/v1/assess", 200),
        ("POST", "/v1/assess", 422),
    ]
    assert all(set(e) == {"event", "method", "path", "status", "latency_ms"} for e in logs)
    assert all(e["latency_ms"] >= 0 for e in logs)
    for leaked in ("Zebedee", "Quixote", "123457", "999-12-3456"):
        assert leaked not in caplog.text, leaked


def test_health_requests_are_logged(client, caplog):
    caplog.set_level("INFO", logger="credit_risk.api")
    client.get("/health")
    assert request_logs(caplog)[-1]["path"] == "/health"
