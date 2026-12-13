# 🏦 Credit Risk Assessment

[![CI](https://github.com/abhijeetmishra2104/credit-risk-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/abhijeetmishra2104/credit-risk-analysis/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A credit-scoring **decision-support demo** built on a public, likely synthetic loan dataset. A
calibrated weight-of-evidence (WoE) scorecard estimates each applicant's probability of default
(PD), turns it into a points-based Risk Score and a risk band tied to a profit-maximising
approval threshold, applies a lending-policy knock-out rule, and explains every decision with
exact SHAP reason codes. It ships as a Streamlit app and a FastAPI service that share one
prediction path, with a reproducible training command, an audit trail and a
[model card](MODEL_CARD.md). It is **not** a lending system: the model has never seen a real
portfolio, and nothing here should be used to decide on a real person's credit.

**Live demo:** not deployed yet (see [Deployment](#deployment)).

<!-- Screenshot: add docs/screenshot.png, then replace this comment with
     ![The Streamlit app](docs/screenshot.png) -->

---

## Results

Model: a WoE logistic scorecard with Platt calibration, chosen by a rule fixed in advance (the
simplest model within 0.005 validation AUC of the best; it was 0.0049 behind tuned XGBoost).
Split: stratified 60/20/20 train/validation/test, seed 42. Every choice was made on train or
validation data; the **test split was scored once**. Numbers come from `reports/metrics.json`
(model version `20261213-9c13905`).

**Test set (51,070 applicants)**

| Model | ROC-AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.7240 | 0.4481 | 0.3335 | 0.2745 | 0.0945 |
| **WoE scorecard (chosen, calibrated)** | **0.7251** | **0.4502** | **0.3282** | **0.2827** | **0.0941** |
| XGBoost, original notebook settings | 0.7291 | 0.4583 | 0.3421 | 0.2900 | 0.0936 |
| XGBoost, tuned | 0.7315 | 0.4631 | 0.3465 | 0.2953 | 0.0933 |

PR-AUC of a random score is 0.1161 (the default rate). XGBoost leads on test by 0.0065 AUC; the
choice was made on validation and was not revisited, so XGBoost is the recorded challenger.

**Decision policy at the profit-maximising threshold t\* = 0.245** (chosen on validation):

| On the test set | Value |
|---|---|
| Approval rate | 90.77% |
| Default rate among approved loans | 9.41% (portfolio 11.61%) |
| Realised profit vs approving everyone | +59.81M (452.94M vs 393.12M, in the data's currency units) |

| Calibration (validation) | Profit curve (validation) | SHAP summary (validation) |
|---|---|---|
| ![Reliability diagram](reports/figures/calibration.png) | ![Profit by PD cut-off](reports/figures/profit_curve.png) | ![SHAP summary](reports/figures/shap_summary.png) |

---

## How it works

```mermaid
flowchart LR
    A[Applicant inputs] --> B[Schema validation<br/>training ranges and levels]
    B --> C[WoE binning]
    C --> D[Logistic regression<br/>raw log-odds]
    D --> E[Platt calibration]
    E --> F[PD]
    F --> G[Risk Score<br/>PDO 80]
    F --> H[Risk band<br/>multiples of t*]
    B --> K[Knock-out rule<br/>loan > 5x income]
    H --> I[Decision]
    K --> I
    D --> J[SHAP reason codes]
```

Both the Streamlit app and the API call `CreditRiskModel.assess()` in
`src/credit_risk/predict.py`, so the same applicant always gets the same answer.

- **Score scaling.** The Risk Score is a points-to-double-odds scale: 600 points at the
  training base odds of repayment (7.6115:1), and every 80 points doubles those odds; scores are
  clipped to 300–900. Because the model is a linear scorecard and Platt calibration is linear,
  the score is an exact sum of per-feature points (`reports/scorecard_points.csv`).
  See `notebooks/02_modeling`, section 7.
- **Cost-based threshold.** A good loan earns its interest margin over its life; a default loses
  LGD × amount (LGD 0.45, cost of funds 4%). The approval cut-off t\* = 0.245 maximises realised
  profit on validation; the bands sit at 0.5×, 1× and 1.5× t\*. Over LGD 0.30–0.60 and cost of
  funds 2–6%, t\* moves between 0.155 and 0.325. See section 6.
- **Fairness.** `MaritalStatus` (prohibited basis under ECOA / Regulation B) and
  `HasDependents` (familial-status proxy) are not model inputs; `InterestRate` is excluded as
  leakage. Age is kept because it never raises the PD of applicants aged 62+ (checked on every
  retrain). On test, the adverse impact ratio across age bands is 0.7026 and fails the
  four-fifths rule; marital status (0.9942), dependents (0.9969) and education (0.9487) pass.
  See sections 2 and 9 and the [model card](MODEL_CARD.md).

The analysis is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) and
[`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb).

---

## Data

- **Source:** `Loan_default.csv`, the public *Loan Default Prediction Dataset* published on
  Kaggle: 255,347 loans, 16 applicant and loan attributes, a loan identifier and a binary
  `Default` target (11.61% default rate).
- **SHA-256:** `1d7556a9071e7f9e872dc05a0cad174229fb1164b1cf3470ad35eed195c24278`
- **No data dictionary, country, currency or collection date** ships with it; money columns are
  used in the file's own units.
- **It is very likely synthetic** (evidence in `notebooks/01_eda`): every numeric feature is
  almost exactly uniform on its range (Kolmogorov–Smirnov distance to uniform ≤ 0.0191), every
  categorical level is equally common, features are mutually independent (largest Spearman
  |ρ| 0.0047), credit score and interest rate are unrelated (ρ = 0.0004) and credit score barely
  predicts default (IV 0.012). Results show the method, not facts about real borrowers.
- **Not used as model inputs:** `InterestRate` (set by the lender after assessing risk, so not
  available when an application is scored), `MaritalStatus` and `HasDependents` (fair-lending
  policy), `LoanID` (identifier). `InterestRate` is still used to compute loan profit.
- The app and the API never read the CSV; everything they need is in `artifacts/`.

---

## Quickstart

Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/abhijeetmishra2104/credit-risk-analysis.git
cd credit-risk-analysis
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt   # or requirements.txt to run only

streamlit run app.py                     # the app, http://localhost:8501
uvicorn credit_risk.api:app --port 8000  # the API, docs at http://localhost:8000/docs
docker compose up --build                # both, in containers (UI 8501, API 8000)

pytest                                   # tests (add -m "not slow" to skip retraining)
python -m credit_risk.train              # rebuild artifacts/ from configs/train.yaml
```

Settings come from environment variables: `CREDIT_DB_PATH` (assessment history, default
`credit_history.db`), `CREDIT_ARTIFACTS_DIR` (default `artifacts/`) and `SHOW_ALL_HISTORY`
(`true` shows every session's history; by default each browser session sees only its own).
`python scripts/clear_history.py` reports how many history rows exist and deletes them only
with `--yes`.

---

## API

`POST /v1/assess` takes the 13 model features. The request model is generated from
`artifacts/feature_schema.json`, so out-of-range numbers, unknown categories, missing fields
and extra fields return 422 naming the field. `GET /health` and `GET /v1/model-info` (features,
bands, assumptions and test metrics) are also available.

```bash
curl -s -X POST http://127.0.0.1:8000/v1/assess -H 'Content-Type: application/json' -d '{
  "Age": 43, "Income": 82466, "LoanAmount": 127556, "CreditScore": 574,
  "MonthsEmployed": 60, "NumCreditLines": 2, "LoanTerm": 36, "DTIRatio": 0.5,
  "Education": "Bachelor'\''s", "EmploymentType": "Part-time", "HasMortgage": "Yes",
  "LoanPurpose": "Business", "HasCoSigner": "Yes"}'
```

```json
{
  "pd": 0.0842942719531092,
  "score": 641,
  "band": "Approve – standard pricing",
  "severity": "success",
  "decision": "Approve – standard pricing",
  "reasons": [],
  "top_risk_factors": [
    {"feature": "LoanPurpose", "label": "Loan purpose", "value": "Business", "contribution": 0.07042444882754138},
    {"feature": "MonthsEmployed", "label": "Months employed", "value": 60, "contribution": 0.05199310508265706},
    {"feature": "EmploymentType", "label": "Employment type", "value": "Part-time", "contribution": 0.04261658786777353}
  ],
  "model_version": "20261213-9c13905"
}
```

Requests are logged as one JSON line each (method, path, status, latency); request bodies are
never logged.

---

## Deployment

**Streamlit Community Cloud.** Push the repository to GitHub, then at
[share.streamlit.io](https://share.streamlit.io) choose *Create app*, pick the repository and
branch, set the main file to `app.py`, and under *Advanced settings* choose Python 3.12.
`requirements.txt` installs the pinned dependencies and the package itself (`-e .`), the model
artifacts are committed, and the training CSV is not needed at run time. History is stored in
the app's local SQLite file, which Community Cloud does not keep across restarts.

**Hugging Face Spaces (Docker).** Create a Space with the *Docker* SDK and push this repository
to it, adding to the top of this README the Space metadata block (`sdk: docker`,
`app_port: 8501`). The `Dockerfile` builds a non-root image that serves the Streamlit app on
port 8501 with a health check.

---

## Project structure

```text
.
├── app.py                    Streamlit UI over credit_risk.predict, report and db
├── configs/train.yaml        every modelling decision, used by credit_risk.train
├── artifacts/                model.joblib, model_meta.json, feature_schema.json
├── src/credit_risk/
│   ├── predict.py            CreditRiskModel.assess(): the one prediction path
│   ├── api.py                FastAPI service
│   ├── train.py              python -m credit_risk.train
│   ├── report.py             in-memory PDF report
│   ├── db.py                 assessment history, migrations, session scoping
│   ├── config.py             settings from environment variables
│   ├── features.py           preprocessors (WoE, one-hot)
│   ├── woe.py                WoE binning, information value, scorecard
│   ├── scoring.py            Platt calibration, PDO score scale, risk bands
│   ├── economics.py          loan profit and the cost-based threshold
│   ├── policy.py             knock-out rules and band decisions
│   ├── explain.py            SHAP reason codes
│   ├── schema.py             input schema loading and validation
│   ├── schema_builder.py     generates feature_schema.json from the data
│   ├── artifacts.py          loads the saved model bundle
│   ├── data.py               data loading and stratified splits
│   ├── models.py             logistic and XGBoost pipelines (comparison)
│   ├── metrics.py            AUC, KS, Gini, PSI, ECE, gains
│   ├── fairness.py           group report and adverse impact ratio
│   ├── plotting.py           figure style for the notebooks
│   └── __init__.py
├── notebooks/                01_eda and 02_modeling (.py source + executed .ipynb)
├── reports/                  metrics.json, model_comparison.csv, fairness.csv,
│                             gains_table.csv, scorecard_points.csv, figures/
├── scripts/                  build_feature_schema.py, clear_history.py
├── tests/                    unit, API, app (AppTest) and training-reproduction tests
├── .github/workflows/ci.yml  lint, format check and tests on Python 3.11 and 3.12
├── .streamlit/config.toml    Streamlit settings
├── Dockerfile, .dockerignore, docker-compose.yml
├── pyproject.toml            package, pytest, coverage and ruff settings
├── .pre-commit-config.yaml   ruff hooks
├── requirements.txt, requirements-dev.txt
├── Loan_default.csv          training data (not needed at run time)
├── bank_logo.png             logo for the PDF report
├── .gitignore, .python-version
├── MODEL_CARD.md
├── LICENSE
└── README.md
```

---

## Limitations and future work

- **Reject inference.** The data has an outcome for every applicant; a real portfolio only has
  outcomes for approved loans, so default rates for declined-type applicants are unobserved.
- **Out-of-time validation.** The dataset has no dates, so the split is random; a real model is
  validated on a later period.
- **Drift monitoring.** Training score deciles and every feature's reference distribution are
  stored in `model_meta.json` (`monitoring`) for PSI checks; nothing computes them on live
  traffic yet.
- **Champion/challenger.** Tuned XGBoost is 0.0065 test AUC ahead; it could be run in shadow
  mode against the scorecard before any switch.
- **Model form.** LightGBM, or gradient boosting with monotonic constraints, would keep
  explanations monotone while closing the gap to XGBoost.
- **Image size.** The Docker image carries the training-only libraries (XGBoost); splitting
  runtime and training requirements would shrink it.

---

## Author

**Abhijeet Mishra**: [github.com/abhijeetmishra2104](https://github.com/abhijeetmishra2104)
