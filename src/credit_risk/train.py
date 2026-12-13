"""Train the credit-risk scorecard from a config file and write its artifacts.

    python -m credit_risk.train [--config configs/train.yaml] [--output-dir artifacts]

Steps: load the data and split it; fit the pipeline on train; fit the Platt
calibrator on validation; choose the threshold t*, the score anchor and the
risk bands on validation; check that Age does not raise the PD of applicants
aged 62+; score the test split once; write model.joblib, model_meta.json and
feature_schema.json to the output directory.

Every modelling choice is read from the config (configs/train.yaml); nothing
is searched again. notebooks/02_modeling calls the same functions, so the
notebook and this command cannot build different models.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from credit_risk import schema_builder
from credit_risk.data import ID_COLUMN, NUMERIC, ROOT, Splits, load_data, sha256_of, split_data
from credit_risk.economics import optimal_threshold, profit_curve
from credit_risk.explain import make_explainer, shap_by_feature
from credit_risk.features import build_preprocessor
from credit_risk.metrics import score_metrics, threshold_metrics
from credit_risk.models import margin
from credit_risk.scoring import PlattCalibrator, ScoreScale, make_bands, pd_to_score

log = logging.getLogger("credit_risk.train")

DEFAULT_CONFIG = ROOT / "configs" / "train.yaml"
DEFAULT_OUTPUT = ROOT / "artifacts"
REQUIRED_SECTIONS = (
    "data",
    "features",
    "dropped_features",
    "model",
    "calibration",
    "score_scaling",
    "decision",
)
SUPPORTED_MODEL = "WoE scorecard"


# --- Config --------------------------------------------------------------------


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML config, check its sections and resolve the data path."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [s for s in REQUIRED_SECTIONS if s not in (cfg or {})]
    if missing:
        raise ValueError(f"{path}: missing config sections {missing}")
    if cfg["model"]["type"] != SUPPORTED_MODEL:
        raise ValueError(
            f"only the {SUPPORTED_MODEL!r} model is supported, got {cfg['model']['type']!r}"
        )
    if cfg["calibration"]["method"] != "platt":
        raise ValueError("only Platt calibration keeps explanations exactly additive")
    data_path = Path(cfg["data"]["path"])
    cfg["data"]["path"] = data_path if data_path.is_absolute() else ROOT / data_path
    return cfg


def thresholds(cfg: dict) -> np.ndarray:
    grid = cfg["decision"]["threshold_grid"]
    return np.round(np.arange(grid["start"], grid["stop"] + 1e-9, grid["step"]), 3)


# --- Fitting -------------------------------------------------------------------


def split(df: pd.DataFrame, cfg: dict) -> Splits:
    s = cfg["data"]["split"]
    if not s.get("stratified", True):
        raise ValueError("only stratified splits are supported")
    return split_data(df, seed=s["seed"], fractions=s)


def build_pipeline(cfg: dict) -> Pipeline:
    """The unfitted scorecard: WoE binning, then logistic regression."""
    m = cfg["model"]
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(cfg["features"], "woe", **m["woe"])),
            ("model", LogisticRegression(**m["logistic"])),
        ]
    )


def fit_model(train: pd.DataFrame, cfg: dict) -> Pipeline:
    target = cfg["data"]["target"]
    return build_pipeline(cfg).fit(train[cfg["features"]], train[target])


def cross_validate(train: pd.DataFrame, cfg: dict) -> tuple[float, float]:
    """Stratified k-fold CV AUC of the scorecard on train (mean, std)."""
    folds = StratifiedKFold(
        cfg["model"]["cv_folds"], shuffle=True, random_state=cfg["data"]["split"]["seed"]
    )
    scores = cross_val_score(
        build_pipeline(cfg),
        train[cfg["features"]],
        train[cfg["data"]["target"]],
        scoring="roc_auc",
        cv=folds,
    )
    return float(scores.mean()), float(scores.std())


def fit_calibrator(pipeline: Pipeline, valid: pd.DataFrame, cfg: dict) -> PlattCalibrator:
    """Platt scaling of the pipeline's raw margin, fitted on the validation split."""
    return PlattCalibrator().fit(
        margin(pipeline, valid[cfg["features"]]), valid[cfg["data"]["target"]]
    )


def predict_pd(
    pipeline: Pipeline, calibrator: PlattCalibrator, frame: pd.DataFrame, cfg: dict
) -> np.ndarray:
    return calibrator.predict(margin(pipeline, frame[cfg["features"]]))


def choose_threshold(y, pd_, loans: pd.DataFrame, cfg: dict) -> tuple[float, float, float]:
    """(t*, profit at t*, approval rate at t*) on the given split."""
    return optimal_threshold(y, pd_, loans, thresholds(cfg), **cfg["decision"]["assumptions"])


def threshold_sensitivity(y, pd_, loans: pd.DataFrame, cfg: dict) -> list[dict]:
    """t* under every combination of the LGD and cost-of-funds grid."""
    base = cfg["decision"]["assumptions"]
    rows = []
    for lgd in cfg["decision"]["sensitivity"]["lgd"]:
        for cof in cfg["decision"]["sensitivity"]["cof"]:
            t, profit, rate = optimal_threshold(
                y,
                pd_,
                loans,
                thresholds(cfg),
                lgd=lgd,
                cof=cof,
                avg_balance_factor=base["avg_balance_factor"],
            )
            rows.append(
                {"lgd": lgd, "cof": cof, "t_star": t, "profit": profit, "approval_rate": rate}
            )
    return rows


def score_scale(train: pd.DataFrame, cfg: dict) -> ScoreScale:
    """Score scale anchored at the training base odds of repayment."""
    rate = float(train[cfg["data"]["target"]].mean())
    s = cfg["score_scaling"]
    return ScoreScale(
        anchor_score=s["anchor_score"],
        anchor_odds=(1 - rate) / rate,
        pdo=float(s["pdo"]),
        min=s["min"],
        max=s["max"],
    )


def risk_bands(t_star: float, scale: ScoreScale, cfg: dict) -> list[dict]:
    specs = [(b["name"], b["severity"], b["pd_max_multiple"]) for b in cfg["decision"]["bands"]]
    return make_bands(t_star, scale, specs)


def age_62_plus_max_contribution(
    pipeline: Pipeline, calibrator: PlattCalibrator, valid: pd.DataFrame, cfg: dict
) -> float:
    """Largest calibrated log-odds contribution of Age for validation applicants 62+."""
    older = valid.loc[valid["Age"] >= 62, cfg["features"]]
    contrib = shap_by_feature(pipeline, make_explainer(pipeline), older)["Age"]
    return float((calibrator.a * contrib).max())


# --- Evaluation and metadata ---------------------------------------------------


def evaluate(y, pd_, loans: pd.DataFrame, t_star: float, cfg: dict) -> dict[str, float]:
    """Threshold-free metrics, outcomes at t* and realised profit against approve-all."""
    out = {**score_metrics(y, pd_), **threshold_metrics(y, pd_, t_star)}
    curve = profit_curve(y, pd_, loans, thresholds=[t_star, 1.0], **cfg["decision"]["assumptions"])
    out["profit"] = float(curve["profit"].iloc[0])
    out["profit_approve_all"] = float(curve["profit"].iloc[1])
    out["profit_vs_approve_all"] = out["profit"] - out["profit_approve_all"]
    return out


def monitoring_reference(
    scores_train: np.ndarray, train: pd.DataFrame, features: list[str]
) -> dict:
    """Training score deciles and per-feature reference distributions, for PSI."""
    deciles = np.linspace(0, 1, 11)[1:-1]
    reference = {}
    for f in features:
        if f in NUMERIC:
            reference[f] = {
                "type": "numeric",
                "decile_edges": np.quantile(train[f], deciles).tolist(),
            }
        else:
            shares = train[f].value_counts(normalize=True).sort_index()
            reference[f] = {
                "type": "categorical",
                "level_shares": {str(k): float(v) for k, v in shares.items()},
            }
    return {
        "score_decile_edges": np.quantile(scores_train, deciles).tolist(),
        "feature_reference": reference,
    }


def git_short_sha(root: Path = ROOT) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("Malloc")}
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        out = ""
    return out or "nogit"


def model_version(now: datetime, sha: str | None = None) -> str:
    """<YYYYMMDD>-<git short sha>, e.g. 20261213-95f250b."""
    return f"{now:%Y%m%d}-{sha or git_short_sha()}"


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "shap": shap.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


@dataclass
class TrainResult:
    pipeline: Pipeline
    calibrator: PlattCalibrator
    meta: dict[str, Any]
    paths: dict[str, Path]


def selection_record(cfg: dict, evidence: dict | None = None) -> dict:
    """How the model was chosen: the config's record, plus any evidence (e.g. the
    notebook's validation AUCs) merged one level deep."""
    record = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in cfg["model"].get("selection", {}).items()
    }
    for key, value in (evidence or {}).items():
        if isinstance(value, dict) and isinstance(record.get(key), dict):
            record[key] = {**record[key], **value}
        else:
            record[key] = value
    return record


def train(
    cfg: dict,
    output_dir: str | Path = DEFAULT_OUTPUT,
    now: datetime | None = None,
    selection_evidence: dict | None = None,
) -> TrainResult:
    """Run the whole pipeline from the config and write the artifacts.

    ``selection_evidence`` is added to the metadata's model selection record;
    notebooks/02_modeling passes the model comparison it ran.
    """
    t0 = time.perf_counter()
    now = now or datetime.now(UTC)
    features, target = cfg["features"], cfg["data"]["target"]
    data_path = Path(cfg["data"]["path"])

    df = load_data(data_path)
    train_df, valid_df, test_df = split(df, cfg)
    log.info(
        "data %s: %d rows, default rate %.4f; split %d/%d/%d",
        data_path.name,
        len(df),
        df[target].mean(),
        len(train_df),
        len(valid_df),
        len(test_df),
    )

    pipeline = fit_model(train_df, cfg)
    cv_mean, cv_std = cross_validate(train_df, cfg)
    log.info(
        "fitted %s on %d features; %d-fold CV AUC %.4f +/- %.4f",
        cfg["model"]["name"],
        len(features),
        cfg["model"]["cv_folds"],
        cv_mean,
        cv_std,
    )

    calibrator = fit_calibrator(pipeline, valid_df, cfg)
    pd_valid = predict_pd(pipeline, calibrator, valid_df, cfg)
    y_valid = valid_df[target].to_numpy()
    log.info("Platt calibration on validation: a=%.6f b=%.6f", calibrator.a, calibrator.b)

    t_star, profit_star, approval_star = choose_threshold(y_valid, pd_valid, valid_df, cfg)
    log.info(
        "t* = %.3f (validation profit %.2fM, approval %.2f%%)",
        t_star,
        profit_star / 1e6,
        100 * approval_star,
    )
    scale = score_scale(train_df, cfg)
    bands = risk_bands(t_star, scale, cfg)
    log.info(
        "score: %g at odds %.4f:1, PDO %g; band score cut-offs %s",
        scale.anchor_score,
        scale.anchor_odds,
        scale.pdo,
        [round(b["score_min"], 2) for b in bands[:-1]],
    )

    age_limit = cfg.get("fairness", {}).get("age_62_plus_max_contribution")
    if age_limit is not None and "Age" in features:
        age_max = age_62_plus_max_contribution(pipeline, calibrator, valid_df, cfg)
        log.info("largest Age contribution for validation applicants 62+: %+.4f", age_max)
        if age_max > age_limit:
            raise RuntimeError(
                f"Age raises the PD of an applicant aged 62+ by {age_max:+.4f} "
                f"log-odds (limit {age_limit}); the model fails the policy"
            )

    pd_test = predict_pd(pipeline, calibrator, test_df, cfg)
    test_metrics = evaluate(test_df[target].to_numpy(), pd_test, test_df, t_star, cfg)
    log.info(
        "test: AUC %.4f, KS %.4f, Brier %.4f, approval %.2f%%",
        test_metrics["roc_auc"],
        test_metrics["ks"],
        test_metrics["brier"],
        100 * test_metrics["approval_rate"],
    )

    woe_step, lr_step = pipeline.named_steps["preprocessor"], pipeline.named_steps["model"]
    scores_train = pd_to_score(predict_pd(pipeline, calibrator, train_df, cfg), scale)
    meta = {
        "model_version": model_version(now),
        "trained_at": now.isoformat(timespec="seconds"),
        "data": {
            "file": data_path.name,
            "sha256": sha256_of(data_path),
            "rows": len(df),
            "default_rate": round(float(df[target].mean()), 4),
            "split": cfg["data"]["split"],
            "split_rows": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        },
        "features": list(features),
        "dropped_features": cfg["dropped_features"],
        "model": {
            "type": cfg["model"]["type"],
            "estimator": "LogisticRegression",
            "pipeline": "Pipeline(preprocessor=WoEBinner, model=LogisticRegression)",
            "params": {"woe": woe_step.get_params(), "logistic": cfg["model"]["logistic"]},
            "coefficients": dict(zip(features, map(float, lr_step.coef_[0]), strict=True)),
            "intercept": float(lr_step.intercept_[0]),
            "cv_auc_mean": cv_mean,
            "cv_auc_std": cv_std,
            "selection": selection_record(cfg, selection_evidence),
        },
        "calibration": calibrator.to_dict(),
        "score_scaling": scale.to_dict(),
        "decision": {
            "threshold_pd": t_star,
            "assumptions": cfg["decision"]["assumptions"],
            "sensitivity": threshold_sensitivity(y_valid, pd_valid, valid_df, cfg),
            "bands": bands,
        },
        "metrics": {
            "valid": evaluate(y_valid, pd_valid, valid_df, t_star, cfg),
            "test": test_metrics,
        },
        "monitoring": monitoring_reference(scores_train, train_df, features),
        "versions": library_versions(),
    }
    paths = write_artifacts(pipeline, meta, df, cfg, output_dir)
    log.info(
        "wrote %s in %.1fs", ", ".join(str(p) for p in paths.values()), time.perf_counter() - t0
    )
    return TrainResult(pipeline, calibrator, meta, paths)


def write_artifacts(
    pipeline: Pipeline, meta: dict, df: pd.DataFrame, cfg: dict, output_dir: str | Path
) -> dict[str, Path]:
    """model.joblib, model_meta.json and feature_schema.json in output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": out / "model.joblib",
        "meta": out / "model_meta.json",
        "schema": out / "feature_schema.json",
    }
    joblib.dump(pipeline, paths["model"])
    paths["meta"].write_text(json.dumps(meta, indent=2, default=float) + "\n", encoding="utf-8")
    exclude = sorted(f for f in cfg["dropped_features"] if f != ID_COLUMN)
    schema = schema_builder.build_schema(df, Path(cfg["data"]["path"]), exclude)
    schema_builder.write_schema(schema, paths["schema"])
    return paths


def main(argv: list[str] | None = None) -> TrainResult:
    parser = argparse.ArgumentParser(description="Train the credit-risk scorecard.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # sklearn 1.6.1 passes a solver option newer SciPy no longer knows; harmless.
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
    return train(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
