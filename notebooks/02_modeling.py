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

# %% [markdown]
# ## 3. Baselines and a tuned XGBoost (item 9)
#
# All models use the 13 features fixed in section 2, are fitted on train and compared on
# validation.
#
# - **Baseline A: logistic regression.** StandardScaler on numerics, one-hot categoricals
#   (`drop="if_binary"`, `handle_unknown="ignore"`), `max_iter=2000`, no class weights.
# - **Baseline B: WoE scorecard.** Every feature replaced by its weight of evidence
#   (`credit_risk.woe`), then logistic regression: the classic bank scorecard.
# - **XGBoost, legacy settings** (300 trees, depth 5, learning rate 0.05): the original
#   notebook's model on the new features, for reference.
# - **XGBoost, tuned.** One-hot categoricals, numerics unscaled. `RandomizedSearchCV`, 30
#   candidates, stratified 3-fold CV on train, scored by ROC-AUC, seed 42.
#
# **Selection rule (fixed in advance):** choose the model with the highest validation AUC,
# unless baseline A or B is within 0.005 AUC of it; then choose that simpler model (the
# better of the two if both are), because it is easier to interpret and to take through
# model-risk and regulatory review.

# %%
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from credit_risk.woe import make_scorecard

X_train, y_train = xy(train, FEATURES)
candidates = {}

candidates["A: logistic regression"] = logistic_pipeline(FEATURES).fit(X_train, y_train)
candidates["B: WoE scorecard"] = make_scorecard().fit(X_train, y_train)
candidates["XGBoost, legacy settings"] = fit(xgb_pipeline, FEATURES, **LEGACY_XGB_PARAMS)

search_space = {
    "model__n_estimators": randint(200, 1001),
    "model__max_depth": randint(2, 8),
    "model__learning_rate": loguniform(0.01, 0.2),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.5, 0.5),
    "model__min_child_weight": randint(1, 51),
    "model__reg_lambda": loguniform(0.1, 20),
    "model__gamma": uniform(0, 5),
}
# One XGBoost thread per fit and 8 fits in parallel: avoids oversubscribing the CPU.
search = RandomizedSearchCV(
    xgb_pipeline(FEATURES, n_jobs=1), search_space, n_iter=30, scoring="roc_auc",
    cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=-1,
    random_state=SEED, refit=True,
)
t0 = time.time()
search.fit(X_train, y_train)
search_minutes = (time.time() - t0) / 60
cv = pd.DataFrame(search.cv_results_)
best = cv.loc[search.best_index_]
best_params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
best_params = {k: (int(v) if isinstance(v, (np.integer, int)) else float(v))
               for k, v in best_params.items()}
cv_auc_mean, cv_auc_std = float(best["mean_test_score"]), float(best["std_test_score"])
print(f"search: 30 candidates x 3 folds on all {len(X_train):,} training rows "
      f"in {search_minutes:.1f} min")
print(f"best CV AUC {cv_auc_mean:.4f} ± {cv_auc_std:.4f} (std over 3 folds)")
print(json.dumps(best_params, indent=1))
candidates["XGBoost, tuned"] = search.best_estimator_

# %%
top = (cv.sort_values("rank_test_score").head(10)
       [["rank_test_score", "mean_test_score", "std_test_score"]
        + [c for c in cv.columns if c.startswith("param_")]])
top.columns = [c.removeprefix("param_model__") for c in top.columns]
top

# %% [markdown]
# ### Class imbalance: `scale_pos_weight` (item 8)
#
# No oversampling, undersampling or SMOTE. Re-weighting the classes changes the prior the
# model learns, so its outputs stop being real default probabilities, which expected loss
# and pricing need. The check: the tuned settings refitted with `scale_pos_weight` equal to
# the negative/positive ratio on train.

# %%
spw = float((y_train == 0).sum() / (y_train == 1).sum())
weighted = fit(xgb_pipeline, FEATURES, **{**best_params, "scale_pos_weight": spw})
imbalance = pd.DataFrame([
    evaluate("imbalance", "scale_pos_weight=1", "XGBoost, tuned", candidates["XGBoost, tuned"],
             FEATURES),
    evaluate("imbalance", f"scale_pos_weight={spw:.2f}", "XGBoost, tuned", weighted, FEATURES),
]).set_index("variant")[["roc_auc", "pr_auc", "ks", "brier", "log_loss", "ece"]]
print(f"negatives per positive on train: {spw:.4f}")
imbalance

# %% [markdown]
# **Imbalance decision: keep `scale_pos_weight=1`.** Weighting the positives by 7.61 leaves
# ranking unchanged (AUC 0.7243 → 0.7238, PR-AUC 0.2860 → 0.2856) but destroys calibration:
# Brier 0.0939 → 0.2087, log loss 0.3233 → 0.6046, ECE 0.0041 → 0.3213. The weighted model's
# "probabilities" are no longer default rates. Imbalance is handled where it belongs: in the
# cost-based threshold (section 7) and in metrics that hold up under imbalance (PR-AUC, KS,
# the gains table), not by distorting the training prior.

# %% [markdown]
# ## 4. Model comparison on validation and selection

# %%
selection = pd.DataFrame([
    evaluate("model selection", "final features", name, pipe, FEATURES)
    for name, pipe in candidates.items()
]).set_index("model")
selection[["roc_auc", "gini", "ks", "pr_auc", "pr_auc_baseline", "brier", "log_loss", "ece"]]

# %%
SIMPLE = ["A: logistic regression", "B: WoE scorecard"]
best_auc_model = selection["roc_auc"].idxmax()
best_auc = selection.loc[best_auc_model, "roc_auc"]
close_simple = selection.loc[SIMPLE][selection.loc[SIMPLE, "roc_auc"] >= best_auc - 0.005]
chosen_name = (close_simple["roc_auc"].idxmax() if len(close_simple) else best_auc_model)
chosen = candidates[chosen_name]
print(f"highest validation AUC: {best_auc_model} ({best_auc:.4f})")
for name in SIMPLE:
    gap = best_auc - selection.loc[name, "roc_auc"]
    print(f"  {name}: {selection.loc[name, 'roc_auc']:.4f}, gap {gap:.4f} "
          f"({'within' if gap <= 0.005 else 'outside'} 0.005)")
print(f"chosen model: {chosen_name}")

pd.DataFrame(comparison_rows).to_csv(REPORTS / "model_comparison.csv", index=False)

# %% [markdown]
# **Selection: B, the WoE scorecard.** Tuned XGBoost has the highest validation AUC
# (0.7243; CV 0.7244 ± 0.0007 on train), and the scorecard is 0.0049 behind (0.7194), inside
# the 0.005 margin fixed before the numbers were seen; logistic regression on raw features is
# 0.0082 behind and outside it. The call is close to the line, and the rule is followed as
# written: that is what a pre-registered rule is for.
#
# What the choice costs and buys, on validation: XGBoost is ahead on PR-AUC (0.2860 vs
# 0.2719) and KS (0.3255 vs 0.3176). The scorecard is one coefficient per feature on binned
# values, can be published as a points table (section 8), is exactly additive (its
# explanations are exact, not approximations), and is the model form credit model-risk teams
# and regulators review routinely. The WoE binning also captures the curved Income effect
# that plain logistic regression misses (0.7194 vs 0.7161).

# %%
card = candidates["B: WoE scorecard"]
coef_table = pd.DataFrame({
    "coefficient": card.named_steps["model"].coef_[0],
    "IV (train)": [card.named_steps["preprocessor"].iv_[f] for f in FEATURES],
    "bins": [len(card.named_steps["preprocessor"].bins_[f]["labels"]) for f in FEATURES],
}, index=FEATURES)
print(f"intercept: {card.named_steps['model'].intercept_[0]:.4f}")
coef_table.sort_values("IV (train)", ascending=False).round(4)

# %% [markdown]
# Every coefficient except LoanTerm's is close to −1, which is what a well-behaved WoE
# scorecard looks like: a WoE value is already the feature's log-odds contribution, so the
# regression mostly confirms it (the sign is negative because WoE = ln(%good/%bad) and the
# model predicts default). LoanTerm, with no signal in EDA, gets a coefficient near 0.
