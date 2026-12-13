"""Loading the saved model bundle the app scores with."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from credit_risk.artifacts import ARTIFACTS_DIR, load_model
from credit_risk.policy import band_from_pd, band_from_score
from credit_risk.schema import defaults, load_schema


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def applicant(model):
    typical = defaults(load_schema())
    return pd.DataFrame([{f: typical[f] for f in model.features}])


def test_bundle_matches_metadata(model):
    assert model.version == model.meta["model_version"]
    assert model.features == list(model.pipeline.feature_names_in_)
    assert model.calibrator.a == model.meta["calibration"]["a"]
    assert model.scale.pdo == model.meta["score_scaling"]["pdo"]
    assert len(model.bands) == len(model.meta["decision"]["bands"])


def test_typical_applicant_is_scored(model, applicant):
    pd_ = model.predict_pd(applicant)[0]
    score = model.risk_score(pd_)
    assert 0 < pd_ < 1 and 300 <= score <= 900
    assert band_from_pd(pd_, model.bands) == band_from_score(score, model.bands)


def test_explanation_matches_the_pd(model, applicant):
    expl = model.explain(applicant)
    pd_ = model.predict_pd(applicant)[0]
    assert expl.attrs["base_value"] + expl["contribution"].sum() == pytest.approx(
        logit(pd_), abs=1e-6
    )
    assert set(expl["feature"]) == set(model.features)


def test_extra_columns_are_ignored(model, applicant):
    wider = applicant.assign(InterestRate=12.0, MaritalStatus="Single")
    np.testing.assert_allclose(model.predict_pd(wider), model.predict_pd(applicant))


def test_mismatched_artifacts_are_rejected(tmp_path):
    for name in ("model.joblib", "model_meta.json"):
        shutil.copy(ARTIFACTS_DIR / name, tmp_path / name)
    meta = json.loads((tmp_path / "model_meta.json").read_text())
    meta["features"] = meta["features"][::-1]
    (tmp_path / "model_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="disagree"):
        load_model(tmp_path)
