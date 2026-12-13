"""The training CLI on a small synthetic dataset (fast; the real data is in the slow test)."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from credit_risk import train as tr
from credit_risk.artifacts import load_model
from credit_risk.data import CATEGORICAL, COLUMNS
from credit_risk.schema import load_schema

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
LEVELS = {
    "Education": ["Bachelor's", "High School", "Master's", "PhD"],
    "EmploymentType": ["Full-time", "Part-time", "Self-employed", "Unemployed"],
    "MaritalStatus": ["Divorced", "Married", "Single"],
    "HasMortgage": ["No", "Yes"],
    "HasDependents": ["No", "Yes"],
    "LoanPurpose": ["Auto", "Business", "Education", "Home", "Other"],
    "HasCoSigner": ["No", "Yes"],
}


def synthetic_loans(n: int = 4_000, age_slope: float = -0.04, seed: int = 0) -> pd.DataFrame:
    """Loans with the real columns; default risk falls with age when age_slope < 0."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "LoanID": [f"ID{i:06d}" for i in range(n)],
        "Age": rng.integers(18, 70, n),
        "Income": rng.integers(15_000, 150_000, n),
        "LoanAmount": rng.integers(5_000, 250_000, n),
        "CreditScore": rng.integers(300, 850, n),
        "MonthsEmployed": rng.integers(0, 120, n),
        "NumCreditLines": rng.integers(1, 5, n),
        "InterestRate": rng.integers(200, 2500, n) / 100,
        "LoanTerm": rng.choice([12, 24, 36, 48, 60], n),
        "DTIRatio": rng.integers(10, 90, n) / 100,
        **{c: rng.choice(LEVELS[c], n) for c in CATEGORICAL},
    })
    logit = (-2 + age_slope * (df["Age"] - 43) - 0.004 * (df["CreditScore"] - 575)
             + 0.8 * (df["EmploymentType"] == "Unemployed"))
    df["Default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[COLUMNS]


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "loans.csv"
    synthetic_loans().to_csv(path, index=False)
    cfg = tr.load_config()
    cfg["data"]["path"] = path
    return cfg


@pytest.fixture
def result(cfg, tmp_path):
    return tr.train(cfg, tmp_path / "out", now=NOW)


def test_writes_artifacts_the_app_can_load(result, tmp_path):
    out = tmp_path / "out"
    assert {p.name for p in out.iterdir()} == {"model.joblib", "model_meta.json",
                                               "feature_schema.json"}
    model = load_model(out)
    assert model.features == result.meta["features"]
    schema = load_schema(out / "feature_schema.json")
    assert [f["name"] for f in schema["features"]] == result.meta["features"]
    assert set(schema["excluded_features"]) == {"InterestRate", "MaritalStatus",
                                                "HasDependents"}


def test_metadata_records_the_run(result, cfg):
    meta = result.meta
    assert meta["model_version"].startswith("20261213-")
    assert meta["trained_at"] == "2026-12-13T12:00:00+00:00"
    assert meta["data"]["rows"] == 4_000
    assert sum(meta["data"]["split_rows"].values()) == 4_000
    assert meta["model"]["params"]["woe"] == cfg["model"]["woe"]
    assert [b["name"] for b in meta["decision"]["bands"]] == [
        b["name"] for b in cfg["decision"]["bands"]]
    assert meta["decision"]["threshold_pd"] in tr.thresholds(cfg)
    assert len(meta["decision"]["sensitivity"]) == 9
    assert 0.5 < meta["metrics"]["test"]["roc_auc"] <= 1
    assert len(meta["monitoring"]["score_decile_edges"]) == 9
    written = json.loads(result.paths["meta"].read_text(encoding="utf-8"))
    assert written["model_version"] == meta["model_version"]


def test_bands_follow_the_configured_multiples(result):
    t = result.meta["decision"]["threshold_pd"]
    edges = [b["pd_max"] for b in result.meta["decision"]["bands"]]
    assert edges == pytest.approx([0.5 * t, t, 1.5 * t, 1.0])


def test_age_policy_violation_stops_training(cfg, tmp_path):
    synthetic_loans(age_slope=+0.04).to_csv(cfg["data"]["path"], index=False)
    with pytest.raises(RuntimeError, match="62\\+"):
        tr.train(cfg, tmp_path / "out", now=NOW)
    assert not (tmp_path / "out").exists()


def test_cli_reads_config_and_output_dir(cfg, tmp_path):
    raw = yaml.safe_load(tr.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["data"]["path"] = str(cfg["data"]["path"])
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = tr.main(["--config", str(config), "--output-dir", str(tmp_path / "cli"),
                      "--log-level", "WARNING"])
    assert (tmp_path / "cli" / "model.joblib").exists()
    assert result.meta["features"] == raw["features"]


def test_model_version_format():
    assert tr.model_version(NOW, "abc1234") == "20261213-abc1234"
    assert tr.git_short_sha()  # a sha, or "nogit" outside a repository


@pytest.mark.parametrize(("section", "value", "message"), [
    ("model", {"type": "XGBoost"}, "only the 'WoE scorecard'"),
    ("calibration", {"method": "isotonic"}, "Platt"),
])
def test_config_rejects_unsupported_choices(tmp_path, section, value, message):
    raw = yaml.safe_load(tr.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw[section] = {**raw[section], **value}
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        tr.load_config(path)


def test_config_requires_every_section(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("features: [Age]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing config sections"):
        tr.load_config(path)


def test_config_resolves_relative_data_path():
    cfg = tr.load_config()
    assert cfg["data"]["path"].is_absolute()
    assert cfg["data"]["path"].name == "Loan_default.csv"


def test_selection_evidence_is_merged_into_the_record():
    cfg = tr.load_config()
    record = tr.selection_record(cfg, {"valid_auc": {"A": 0.7},
                                       "runner_up": {"cv_auc_mean": 0.72}})
    assert record["valid_auc"] == {"A": 0.7}
    assert record["runner_up"]["cv_auc_mean"] == 0.72
    assert record["runner_up"]["params"] == cfg["model"]["selection"]["runner_up"]["params"]
    assert "cv_auc_mean" not in cfg["model"]["selection"]["runner_up"]  # config untouched
