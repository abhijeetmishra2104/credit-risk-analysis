"""The saved model and its metadata: the contract the app and monitoring rely on."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import shap
import sklearn
from sklearn.metrics import roc_auc_score

from conftest import ROOT
from credit_risk.models import margin
from credit_risk.schema import defaults, load_schema
from credit_risk.scoring import PlattCalibrator, ScoreScale, pd_to_score

ARTIFACTS = ROOT / "artifacts"

CONTRACT = {
    "model_version": None,
    "trained_at": None,
    "data": ["file", "sha256", "rows", "default_rate", "split"],
    "features": None,
    "dropped_features": None,
    "model": ["type", "params", "cv_auc_mean", "cv_auc_std"],
    "calibration": ["method", "a", "b"],
    "score_scaling": ["anchor_score", "anchor_odds", "pdo", "min", "max"],
    "decision": ["threshold_pd", "assumptions", "sensitivity", "bands"],
    "metrics": ["valid", "test"],
    "monitoring": ["score_decile_edges", "feature_reference"],
    "versions": ["python", "sklearn", "xgboost", "shap", "pandas"],
}


@pytest.fixture(scope="module")
def meta():
    return json.loads((ARTIFACTS / "model_meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(ARTIFACTS / "model.joblib")


def test_every_contract_key_is_present(meta):
    for key, children in CONTRACT.items():
        assert key in meta, key
        for child in children or []:
            assert child in meta[key], f"{key}.{child}"


def test_metadata_features_are_the_pipeline_inputs(meta, pipeline):
    assert meta["features"] == list(pipeline.feature_names_in_)
    assert list(pipeline.named_steps) == ["preprocessor", "model"]


def test_dropped_features_have_reasons_and_are_not_used(meta):
    dropped = meta["dropped_features"]
    assert {"LoanID", "InterestRate", "MaritalStatus", "HasDependents"} <= set(dropped)
    assert all(isinstance(reason, str) and reason for reason in dropped.values())
    assert not set(dropped) & set(meta["features"])


def test_data_provenance_matches_the_csv(meta):
    from credit_risk.data import sha256_of

    assert meta["data"]["sha256"] == sha256_of(ROOT / meta["data"]["file"])
    assert meta["data"]["split"] == {
        "train": 0.6,
        "valid": 0.2,
        "test": 0.2,
        "seed": 42,
        "stratified": True,
    }


def test_bands_are_ordered_and_cover_unit_interval(meta):
    bands = meta["decision"]["bands"]
    edges = [b["pd_max"] for b in bands]
    assert edges == sorted(edges) and len(set(edges)) == len(edges)
    assert edges[0] > 0 and edges[-1] == 1.0
    scores = [b["score_min"] for b in bands]
    assert scores == sorted(scores, reverse=True)
    assert [b["severity"] for b in bands] == ["success", "info", "warning", "error"]
    t = meta["decision"]["threshold_pd"]
    assert edges[:3] == pytest.approx([0.5 * t, t, 1.5 * t])


def test_band_score_cutoffs_follow_the_score_scale(meta):
    scale = ScoreScale(**meta["score_scaling"])
    for band in meta["decision"]["bands"]:
        assert band["score_min"] == pytest.approx(float(pd_to_score(band["pd_max"], scale)))


def test_schema_defaults_get_a_probability(meta, pipeline):
    row = {f: defaults(load_schema())[f] for f in meta["features"]}
    frame = pd.DataFrame([row])[meta["features"]]
    pd_ = PlattCalibrator.from_dict(meta["calibration"]).predict(margin(pipeline, frame))[0]
    assert 0 < pd_ < 1


def test_monitoring_edges_are_increasing(meta):
    edges = meta["monitoring"]["score_decile_edges"]
    assert len(edges) == 9 and np.all(np.diff(edges) > 0)
    assert set(meta["monitoring"]["feature_reference"]) == set(meta["features"])


def test_report_metrics_match_metadata(meta):
    report = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert report["model_version"] == meta["model_version"]
    assert report["test"]["chosen"] == meta["metrics"]["test"]


def test_installed_libraries_match_training_versions(meta):
    assert meta["versions"]["sklearn"] == sklearn.__version__
    assert meta["versions"]["shap"] == shap.__version__


@pytest.mark.slow
def test_model_reproduces_its_own_test_metrics(meta, pipeline):
    """Re-score the test split: AUC and approval rate match the saved metrics."""
    from credit_risk.data import TARGET, load_data, split_data

    test = split_data(load_data()).test
    calibrator = PlattCalibrator.from_dict(meta["calibration"])
    pd_test = calibrator.predict(margin(pipeline, test[meta["features"]]))
    saved = meta["metrics"]["test"]
    assert roc_auc_score(test[TARGET], pd_test) == pytest.approx(saved["roc_auc"], abs=1e-6)
    approval = np.mean(pd_test <= meta["decision"]["threshold_pd"])
    assert approval == pytest.approx(saved["approval_rate"], abs=1e-9)
