# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Modelling: features, model choice, calibration, threshold, evaluation
#
# Data: `Loan_default.csv` (see `01_eda` for provenance and the evidence that it is
# synthetic). Split: stratified 60/20/20 train / validation / test, seed 42.
#
# **Rules this notebook follows**
# - Every choice (features, model, hyperparameters, calibration, threshold, score scaling)
#   is made on **train or validation** data.
# - The **test split is scored once**, in section 9, after every choice is fixed.
# - Decision rules are written down *before* the numbers they apply to.

# %%
import json
import platform
import time
import warnings
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LinearRegression

from credit_risk.data import (
    CATEGORICAL, DATA_PATH, NUMERIC, ROOT, SEED, SPLIT_FRACTIONS, TARGET,
    load_data, sha256_of, split_data, xy,
)
from credit_risk.fairness import age_band
from credit_risk.metrics import score_metrics
from credit_risk.models import LEGACY_XGB_PARAMS, logistic_pipeline, xgb_pipeline
from credit_risk.plotting import PRIMARY, REFERENCE, SERIES, apply_style, save

# sklearn 1.6.1 passes a solver option newer SciPy no longer knows; harmless.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")
apply_style()
pd.set_option("display.width", 160, "display.precision", 4, "display.max_columns", 30)
np.random.seed(SEED)

REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
REPORTS.mkdir(exist_ok=True)

df = load_data()
splits = split_data(df)
train, valid, test = splits
data_info = {
    "file": DATA_PATH.name, "sha256": sha256_of(DATA_PATH), "rows": len(df),
    "default_rate": round(float(df[TARGET].mean()), 4),
}
pd.DataFrame({
    "rows": [len(p) for p in splits],
    "default_rate": [p[TARGET].mean() for p in splits],
}, index=["train", "valid", "test"])

# %%
# Every validation-set comparison in this notebook is appended here and saved to
# reports/model_comparison.csv; the `variant` column says what was varied.
comparison_rows = []


def evaluate(stage, variant, model_name, pipeline, features, frame=valid):
    """Validation metrics for a fitted pipeline, recorded in comparison_rows."""
    p = pipeline.predict_proba(frame[features])[:, 1]
    row = {"stage": stage, "variant": variant, "model": model_name,
           "n_features": len(features), **score_metrics(frame[TARGET], p)}
    comparison_rows.append(row)
    return row


def fit(builder, features, **params):
    return builder(features, **params).fit(*xy(train, features))


ALL_FEATURES = NUMERIC + CATEGORICAL  # LoanID is an identifier, never a feature
dropped_features = {"LoanID": "identifier, not a borrower attribute"}

# %% [markdown]
# ## 1. Target leakage: `InterestRate` (item 12)
#
# Lenders price a loan *after* assessing the applicant, so in a real application the
# interest rate is an output of risk assessment, not an input. A model that uses it partly
# learns the previous underwriter's decision, and the rate does not exist yet when a new
# application is scored.
#
# **Decision rule (fixed in advance):** drop `InterestRate` from the model whatever the AUC
# difference, report the cost, and keep using it in the profit calculation (section 7),
# where it is the price that sets the profit on a good loan.
#
# Ablation: the original notebook's XGBoost settings and a logistic regression, each fitted
# on train with and without `InterestRate`, scored on validation.

# %%
NO_RATE = [f for f in ALL_FEATURES if f != "InterestRate"]
leak = []
for name, builder, params in [("logistic", logistic_pipeline, {}),
                              ("xgboost (legacy settings)", xgb_pipeline, LEGACY_XGB_PARAMS)]:
    for variant, feats in [("with InterestRate", ALL_FEATURES),
                           ("without InterestRate", NO_RATE)]:
        leak.append(evaluate("leakage", variant, name, fit(builder, feats, **params), feats))
leak = pd.DataFrame(leak)
leak_cost = leak.pivot(index="model", columns="variant", values="roc_auc")
leak_cost["AUC cost of dropping"] = (leak_cost["with InterestRate"]
                                     - leak_cost["without InterestRate"])
leak_cost

# %% [markdown]
# Does the rate encode a prior risk assessment here? If it did, it would be predictable from
# the applicant's other attributes, CreditScore above all.

# %%
rate_corr = (train[NUMERIC].corr(method="spearman")["InterestRate"]
             .drop("InterestRate").rename("spearman with InterestRate"))
X_dummies = pd.get_dummies(train[NO_RATE], drop_first=True, dtype=float)
rate_r2 = LinearRegression().fit(X_dummies, train["InterestRate"]).score(
    pd.get_dummies(valid[NO_RATE], drop_first=True, dtype=float), valid["InterestRate"])
print(f"validation R² of InterestRate predicted from all other features: {rate_r2:.5f}")
rate_corr.sort_values(key=abs, ascending=False).round(5).to_frame()

# %% [markdown]
# **Decision: `InterestRate` is dropped from the model features.** Cost on validation:
# logistic AUC 0.7457 → 0.7188 (−0.0269) and XGBoost AUC 0.7510 → 0.7225 (−0.0285). It is the
# second-strongest feature, so this is a real price.
#
# In this dataset the rate does **not** look like a prior underwriting decision: it cannot be
# predicted from the other features (validation R² −0.00013) and its largest |Spearman ρ|
# with any numeric feature is 0.0030 (0.0018 with CreditScore). The generator seems to have
# drawn it independently and fed it into the default probability. That makes it look
# harmless here, but it would not be in a real portfolio, and in any case **the rate does
# not exist when a new application is scored**. A model that needs it cannot be used at
# decision time, so it is excluded on availability grounds.

# %%
dropped_features["InterestRate"] = (
    "not available at decision time: the lender sets the rate after assessing risk (leakage)")
BASE = NO_RATE

# %% [markdown]
# ## 2. Protected attributes (item 13a)
#
# *This is a design decision informed by US fair-lending rules, not legal advice.*
#
# - **`MaritalStatus`** is a prohibited basis for credit decisions under the US Equal Credit
#   Opportunity Act / Regulation B. **Dropped unconditionally.**
# - **`HasDependents`** is a close proxy for familial status and has no sound credit
#   rationale of its own. **Dropped unconditionally.**
# - **`Age`** may be used in an empirically derived, statistically sound scoring system
#   *provided applicants aged 62 or over are not scored worse because of their age*
#   (12 CFR 1002.6(b)(2)). **Rule (fixed in advance):** fit the candidate model with Age,
#   compute TreeSHAP values on validation, and keep Age only if the mean SHAP contribution of
#   Age for applicants aged 62+ is ≤ 0 in log-odds (Age does not raise their predicted risk).
#   The AUC with and without Age is reported either way.

# %%
NO_FAMILY = [f for f in BASE if f not in ("MaritalStatus", "HasDependents")]
fam = []
for name, builder, params in [("logistic", logistic_pipeline, {}),
                              ("xgboost (legacy settings)", xgb_pipeline, LEGACY_XGB_PARAMS)]:
    for variant, feats in [("with MaritalStatus, HasDependents", BASE),
                           ("without MaritalStatus, HasDependents", NO_FAMILY)]:
        fam.append(evaluate("protected attributes", variant, name,
                            fit(builder, feats, **params), feats))
fam = pd.DataFrame(fam).pivot(index="model", columns="variant", values="roc_auc")
fam["AUC cost of dropping"] = fam.iloc[:, 0] - fam.iloc[:, 1]
fam

# %%
dropped_features["MaritalStatus"] = (
    "prohibited basis under ECOA / Regulation B (marital status)")
dropped_features["HasDependents"] = (
    "proxy for familial status with no sound credit rationale (fair-lending policy)")

# Age check on the candidate model: legacy XGBoost settings on the remaining features.
age_model = fit(xgb_pipeline, NO_FAMILY, **LEGACY_XGB_PARAMS)
Xt_valid = age_model.named_steps["preprocessor"].transform(valid[NO_FAMILY])
age_names = list(age_model.named_steps["preprocessor"].get_feature_names_out())
age_shap = shap.TreeExplainer(age_model.named_steps["model"]).shap_values(Xt_valid)
age_contrib = pd.Series(age_shap[:, age_names.index("num__Age")], index=valid.index)

by_band = (pd.DataFrame({"band": age_band(valid["Age"]).values, "age_shap": age_contrib.values,
                         "default": valid[TARGET].values})
           .groupby("band", observed=True)
           .agg(rows=("age_shap", "size"), mean_age_shap=("age_shap", "mean"),
                max_age_shap=("age_shap", "max"), default_rate=("default", "mean")))
mean_shap_62 = float(age_contrib[valid["Age"] >= 62].mean())
share_positive_62 = float((age_contrib[valid["Age"] >= 62] > 0).mean())
print(f"mean Age SHAP for applicants 62+: {mean_shap_62:+.4f} log-odds; "
      f"share of 62+ applicants whom Age pushes towards default: {share_positive_62:.4f}")
by_band

# %%
NO_AGE = [f for f in NO_FAMILY if f != "Age"]
age_rows = []
for name, builder, params in [("logistic", logistic_pipeline, {}),
                              ("xgboost (legacy settings)", xgb_pipeline, LEGACY_XGB_PARAMS)]:
    for variant, feats in [("with Age", NO_FAMILY), ("without Age", NO_AGE)]:
        age_rows.append(evaluate("age", variant, name, fit(builder, feats, **params), feats))
age_auc = pd.DataFrame(age_rows).pivot(index="model", columns="variant", values="roc_auc")
age_auc["AUC cost of dropping"] = age_auc["with Age"] - age_auc["without Age"]

KEEP_AGE = mean_shap_62 <= 0
FEATURES = NO_FAMILY if KEEP_AGE else NO_AGE
if not KEEP_AGE:
    dropped_features["Age"] = "applicants 62+ scored worse because of age (Regulation B)"
print(f"Keep Age: {KEEP_AGE}. Final feature set ({len(FEATURES)}): {FEATURES}")
age_auc

# %% [markdown]
# **Decisions.**
# - `MaritalStatus` and `HasDependents` are dropped. Together they cost 0.0026 AUC (logistic,
#   0.7188 → 0.7161) and 0.0028 (XGBoost, 0.7225 → 0.7197).
# - **Age passes the 62+ check and is kept.** The mean Age SHAP contribution for applicants
#   aged 62+ is −0.9403 log-odds, the largest single contribution in that band is −0.6125,
#   and the share of 62+ applicants whom Age pushes towards default is 0.0000: Age lowers
#   every older applicant's predicted risk, consistent with the 5.05% default rate in that
#   band against 20.80% for under-25s. Dropping Age would cost 0.0559 AUC (logistic) and
#   0.0570 (XGBoost), making it the most valuable feature in the model.
# - Age still drives large differences between younger and older applicants
#   (mean contribution +0.7452 for under-25s). Regulation B permits that in a validated
#   model, but section 10 audits the resulting approval rates by age band.
# - **Final feature set (13):** Age, Income, LoanAmount, CreditScore, MonthsEmployed,
#   NumCreditLines, LoanTerm, DTIRatio, Education, EmploymentType, HasMortgage, LoanPurpose,
#   HasCoSigner. Section 11 re-runs the 62+ check on the final model.
