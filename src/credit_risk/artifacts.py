"""Load the saved model and everything needed to score and explain an applicant.

Built once from artifacts/model.joblib and artifacts/model_meta.json; needs no
training data at run time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk.explain import explain_one, make_explainer
from credit_risk.models import margin
from credit_risk.policy import Band, load_bands
from credit_risk.scoring import PlattCalibrator, ScoreScale, pd_to_score

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


@dataclass(frozen=True)
class ScoringModel:
    pipeline: Pipeline
    meta: dict[str, Any]
    calibrator: PlattCalibrator
    scale: ScoreScale
    bands: tuple[Band, ...]
    explainer: Any

    @property
    def features(self) -> list[str]:
        return list(self.meta["features"])

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default for each row."""
        return self.calibrator.predict(margin(self.pipeline, frame[self.features]))

    def risk_score(self, pd_: float) -> float:
        return float(pd_to_score(pd_, self.scale))

    def explain(self, row: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions in calibrated log-odds (see explain_one)."""
        return explain_one(self.pipeline, self.explainer, row[self.features], self.calibrator)


def load_model(artifacts_dir: str | Path = ARTIFACTS_DIR) -> ScoringModel:
    artifacts_dir = Path(artifacts_dir)
    meta_path = artifacts_dir / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pipeline = joblib.load(artifacts_dir / "model.joblib")
    if list(pipeline.feature_names_in_) != meta["features"]:
        raise ValueError("model.joblib and model_meta.json disagree on the features")
    return ScoringModel(
        pipeline=pipeline,
        meta=meta,
        calibrator=PlattCalibrator.from_dict(meta["calibration"]),
        scale=ScoreScale(**meta["score_scaling"]),
        bands=load_bands(meta_path),
        explainer=make_explainer(pipeline),
    )
