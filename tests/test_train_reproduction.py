"""Retraining from configs/train.yaml reproduces the committed model artifacts."""

import json

import pytest

from conftest import ROOT
from credit_risk import train as tr

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def committed():
    return json.loads((ROOT / "artifacts" / "model_meta.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def retrained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    return tr.train(tr.load_config(), out).meta


def test_test_auc_matches_committed_model(retrained, committed):
    assert retrained["metrics"]["test"]["roc_auc"] == pytest.approx(
        committed["metrics"]["test"]["roc_auc"], abs=0.002)


def test_threshold_matches_committed_model(retrained, committed):
    assert retrained["decision"]["threshold_pd"] == pytest.approx(
        committed["decision"]["threshold_pd"], abs=0.01)


def test_feature_list_is_identical(retrained, committed):
    assert retrained["features"] == committed["features"]
    assert retrained["dropped_features"] == committed["dropped_features"]


def test_score_scale_and_bands_match(retrained, committed):
    assert retrained["score_scaling"] == pytest.approx(committed["score_scaling"])
    for new, old in zip(retrained["decision"]["bands"], committed["decision"]["bands"],
                        strict=True):
        assert new["name"] == old["name"]
        assert new["pd_max"] == pytest.approx(old["pd_max"], abs=0.01)
