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
# - The **test split is scored once**, in section 8, after every choice is fixed.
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
# shap's summary plot draws jitter from NumPy's global RNG, seeded above; harmless.
warnings.filterwarnings("ignore", message="The NumPy global RNG was seeded")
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
# difference, report the cost, and keep using it in the profit calculation (section 6),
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
# with any numeric feature is 0.00301 (0.00182 with CreditScore). The generator seems to have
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
#   model, but section 9 audits the resulting approval rates by age band.
# - **Final feature set (13):** Age, Income, LoanAmount, CreditScore, MonthsEmployed,
#   NumCreditLines, LoanTerm, DTIRatio, Education, EmploymentType, HasMortgage, LoanPurpose,
#   HasCoSigner. Section 10 re-runs the 62+ check on the final model.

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
# cost-based threshold (section 6) and in metrics that hold up under imbalance (PR-AUC, KS,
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
# values, can be published as a points table (section 7), is exactly additive (its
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

# %% [markdown]
# ## 5. Calibration (item 11a)
#
# The chosen model's raw margin (log-odds from `decision_function`) on validation is
# calibrated three ways, compared with **2-fold cross-fitting on validation** (fit on half A,
# score half B, then the reverse), so no method is scored on the rows it was fitted to:
# uncalibrated (σ(margin)), **Platt** (1-D logistic regression on the margin, C = 1e6) and
# **isotonic** regression.
#
# **Rule (fixed in advance):** choose Platt unless isotonic improves the Brier score by more
# than 1% relative. Platt keeps calibrated log-odds linear in the margin
# (a · margin + b), so per-feature contributions times `a` still add up exactly to the
# calibrated log-odds and the explanation matches the PD shown. Isotonic is a step function
# and would break that.

# %%
from credit_risk.metrics import calibration_table, expected_calibration_error
from credit_risk.models import margin
from credit_risk.scoring import PlattCalibrator, cross_fit_predict
from sklearn.metrics import brier_score_loss, log_loss

y_valid = valid[TARGET].to_numpy()
margin_valid = margin(chosen, valid[FEATURES])
cal_pds = {m: cross_fit_predict(margin_valid, y_valid, m, n_folds=2, seed=SEED)
           for m in ("uncalibrated", "platt", "isotonic")}
cal_cmp = pd.DataFrame({
    m: {"brier": brier_score_loss(y_valid, p), "log_loss": log_loss(y_valid, p),
        "ece": expected_calibration_error(y_valid, p)}
    for m, p in cal_pds.items()
}).T
cal_cmp["brier vs platt (relative)"] = cal_cmp["brier"] / cal_cmp.loc["platt", "brier"] - 1
isotonic_gain = 1 - cal_cmp.loc["isotonic", "brier"] / cal_cmp.loc["platt", "brier"]
CAL_METHOD = "isotonic" if isotonic_gain > 0.01 else "platt"
print(f"isotonic Brier improvement over Platt: {isotonic_gain:+.4%} -> method: {CAL_METHOD}")
cal_cmp.round(6)

# %%
fig, ax = plt.subplots(figsize=(5.5, 5))
for color, (m, p) in zip(SERIES, cal_pds.items()):
    t = calibration_table(y_valid, p, n_bins=10)
    ax.plot(t["mean_pd"], t["default_rate"], marker="o", color=color, label=m)
lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
ax.plot([0, lim], [0, lim], color=REFERENCE, linewidth=1, linestyle="--", label="perfect")
ax.set_xlabel("mean predicted PD (10 quantile bins)")
ax.set_ylabel("observed default rate")
ax.set_title("Reliability on validation (2-fold cross-fitted)")
ax.legend()
save(fig, "calibration")
plt.show()

# %%
assert CAL_METHOD == "platt", "isotonic would need a non-linear explanation path"
calibrator = PlattCalibrator().fit(margin_valid, y_valid)
pd_valid = calibrator.predict(margin_valid)
print(f"Platt fitted on all validation rows: a = {calibrator.a:.6f}, b = {calibrator.b:.6f}")
valid_metrics = score_metrics(y_valid, pd_valid)
pd.Series(valid_metrics)

# %% [markdown]
# **Calibration decision: Platt.** Isotonic regression does not improve the Brier score; it is
# 0.0643% *worse* than Platt out of fold (log loss 0.3262 vs 0.3256), well short of the 1%
# gain it would need. The scorecard is already close to calibrated: uncalibrated and Platt
# are equal to four decimals (Brier 0.0947, ECE 0.0032 vs 0.0031). Fitted on all validation
# rows, Platt is nearly the identity (a = 0.995987, b = −0.004189), which is expected for a
# logistic model trained on the true class prior. It is kept anyway: it costs nothing, pins
# calibration to held-out data, and keeps the explanation exactly additive.

# %% [markdown]
# ## 6. Cost-based decision threshold (item 10)
#
# **Assumptions** (stored in the model metadata):
# - **LGD = 0.45**, the Basel foundation-IRB loss given default for senior unsecured
#   exposures; exposure at default is taken as the full loan amount (conservative).
# - **Cost of funds = 4%** a year.
# - **Average balance factor = 0.5**: an amortising loan's average outstanding balance is
#   about half the original amount.
#
# A good loan earns `LoanAmount × (InterestRate/100 − cost of funds) × term/12 × 0.5`; a
# default loses `0.45 × LoanAmount`. `InterestRate` is used here as the *price* of the loan,
# which the lender knows when it decides, not as a model input.
#
# Using calibrated PDs on validation, approve every applicant with PD ≤ t and add up the
# realised profit, for t from 0.01 to 0.60 in steps of 0.005. **t\*** is the t with the
# highest profit.

# %%
from credit_risk.economics import (
    DEFAULT_ASSUMPTIONS, breakeven_pd, optimal_threshold, profit_curve,
)

curve = profit_curve(y_valid, pd_valid, valid, **DEFAULT_ASSUMPTIONS)
t_star, profit_star, approval_star = optimal_threshold(y_valid, pd_valid, valid,
                                                       **DEFAULT_ASSUMPTIONS)
approve_all = profit_curve(y_valid, pd_valid, valid, thresholds=[1.0],
                           **DEFAULT_ASSUMPTIONS).iloc[0]
# The old app approved scores >= 750 with score = 900 - 600 * PD, i.e. PD <= 0.25.
OLD_CUTOFF_PD = (900 - 750) / 600
old = profit_curve(y_valid, pd_valid, valid, thresholds=[OLD_CUTOFF_PD],
                   **DEFAULT_ASSUMPTIONS).iloc[0]
at_star = curve.loc[curve["threshold"] == t_star].iloc[0]
policies = pd.DataFrame([
    {"policy": f"t* = {t_star:.3f}", "profit": profit_star, "approval_rate": approval_star,
     "approved_default_rate": at_star["approved_default_rate"]},
    {"policy": "approve everyone", "profit": approve_all["profit"], "approval_rate": 1.0,
     "approved_default_rate": approve_all["approved_default_rate"]},
    {"policy": f"old 750 cut-off (PD <= {OLD_CUTOFF_PD:.2f})", "profit": old["profit"],
     "approval_rate": old["approval_rate"],
     "approved_default_rate": old["approved_default_rate"]},
]).set_index("policy")
policies["profit vs approve-all"] = policies["profit"] - approve_all["profit"]
policies["relative to approve-all"] = policies["profit"] / approve_all["profit"] - 1
print("profit in millions:", (policies["profit"] / 1e6).round(2).to_dict())
policies

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve["threshold"], curve["profit"] / 1e6, color=PRIMARY, label="approve PD ≤ t")
ax.axhline(approve_all["profit"] / 1e6, color=REFERENCE, linewidth=1, linestyle="--",
           label="approve everyone")
ax.axvline(OLD_CUTOFF_PD, color=SERIES[1], linewidth=1, linestyle=":",
           label=f"old 750 cut-off (PD {OLD_CUTOFF_PD:.2f})")
ax.plot([t_star], [profit_star / 1e6], marker="o", markersize=8, color=PRIMARY,
        markeredgecolor="white", markeredgewidth=2)
ax.annotate(f"t* = {t_star:.3f}\n{profit_star / 1e6:,.1f}M, approve {approval_star:.1%}",
            (t_star, profit_star / 1e6), textcoords="offset points", xytext=(15, -70),
            fontsize=8)
ax.set_xlabel("PD threshold t (approve if calibrated PD ≤ t)")
ax.set_ylabel("realised profit on validation (millions)")
ax.set_title("Profit curve on validation (LGD 0.45, cost of funds 4%)")
ax.legend(loc="lower right")
save(fig, "profit_curve")
plt.show()

# %% [markdown]
# **Sensitivity of t\*** to the two assumptions that matter most.

# %%
sens_rows = []
for lgd in (0.30, 0.45, 0.60):
    for cof in (0.02, 0.04, 0.06):
        t, prof, rate = optimal_threshold(y_valid, pd_valid, valid, lgd=lgd, cof=cof,
                                          avg_balance_factor=0.5)
        sens_rows.append({"lgd": lgd, "cof": cof, "t_star": t, "profit": prof,
                          "approval_rate": rate})
sensitivity = pd.DataFrame(sens_rows)
sensitivity.pivot(index="lgd", columns="cof", values="t_star")

# %%
sensitivity.pivot(index="lgd", columns="cof", values="approval_rate").round(4)

# %% [markdown]
# **Closed-form check.** A single loan has positive expected profit when
# PD < m / (m + LGD), where m = (rate − cost of funds) · term/12 · 0.5 is its lifetime margin
# per unit of exposure.

# %%
typical_rate, typical_term = valid["InterestRate"].median(), valid["LoanTerm"].median()
typical_breakeven = float(breakeven_pd(typical_rate, typical_term, **DEFAULT_ASSUMPTIONS))
loan_breakeven = breakeven_pd(valid["InterestRate"], valid["LoanTerm"], **DEFAULT_ASSUMPTIONS)
print(f"typical loan (median rate {typical_rate:.2f}%, median term {typical_term:.0f} months): "
      f"break-even PD = {typical_breakeven:.4f}; t* = {t_star:.3f}")
pd.Series(loan_breakeven).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4)

# %% [markdown]
# **Threshold decision: t\* = 0.245.** Approving applicants with calibrated PD ≤ 0.245 earns
# 448.66M on validation against 390.90M for approving everyone (+57.77M, +14.78%), approves
# 91.13% of applicants, and cuts the default rate among approved loans from 11.61% to 9.48%.
#
# - The curve is flat near the top: the profit at t\* differs little from neighbouring
#   thresholds, so t\* is a region rather than a knife-edge.
# - The old app's 750 cut-off corresponds to PD 0.25 under the old linear map and, applied to
#   *these* calibrated PDs, would land almost on t\* (447.69M, 91.71% approved). That is a
#   coincidence of the old formula, not a design: the old app had no calibrated PDs, and it
#   also approved the two bands below 750.
# - **Sensitivity:** t\* moves between 0.155 (LGD 0.60, cost of funds 6%) and 0.325 (LGD 0.30,
#   cost of funds 2%), with approval rates from 75.12% to 96.61%. Higher LGD and dearer funding
#   both lower the threshold, as they should. LGD is the assumption to validate first.
# - **Closed form:** a loan at the median rate (13.44%) and term (36 months) breaks even at
#   PD 0.2394, close to t\* = 0.245. Loan-level break-even PDs range from −0.1250 (loans priced
#   below the cost of funds, never profitable) to 0.5385, so a single PD cut-off is a
#   simplification: a loan-specific cut-off, PD < m/(m + LGD), is the natural next step once
#   pricing is part of the decision.

# %% [markdown]
# ## 7. Risk Score and bands (item 11b)
#
# The old app called `int(900 − 600 · PD)` a "CIBIL score". CIBIL is a trademarked credit
# bureau score, and the model already takes a bureau-style `CreditScore` as an input, so the
# new output is called the **Risk Score**, on the standard points-to-double-odds scale:
#
# score = offset + factor · ln(odds of repayment),  factor = PDO / ln 2,
#
# anchored at **600 for the portfolio's base odds** (training default rate). **PDO rule:** the
# largest PDO in {20, 30, 40, 50, 60, 80} that keeps the 1st–99th percentile of validation
# PDs inside [300, 900] unclipped (scores outside are clipped).
#
# **Bands in PD space, tied to t\*:** ≤ 0.5·t\* *Approve – standard pricing*;
# 0.5·t\*–t\* *Approve – risk-based pricing*; t\*–1.5·t\* *Refer to manual review*;
# > 1.5·t\* *Decline*. Knock-out policy rules still override the bands in the app.

# %%
from credit_risk.scoring import ScoreScale, assign_band, choose_pdo, make_bands, pd_to_score

train_rate = float(train[TARGET].mean())
anchor_odds = (1 - train_rate) / train_rate
pdo, pdo_table = choose_pdo(pd_valid, anchor_odds=anchor_odds)
scale = ScoreScale(anchor_score=600, anchor_odds=anchor_odds, pdo=pdo, min=300, max=900)
print(f"training default rate {train_rate:.4f} -> anchor odds {anchor_odds:.4f}:1 at 600; "
      f"chosen PDO = {pdo:g} (factor {scale.factor:.4f}, offset {scale.offset:.4f})")
pdo_table.round(1)

# %%
bands = make_bands(t_star, scale)
valid_band = pd.Series([assign_band(p, bands)["name"] for p in pd_valid], index=valid.index)
band_table = pd.DataFrame(bands).set_index("name")
band_table["valid share"] = valid_band.value_counts(normalize=True).reindex(band_table.index)
band_table["valid default rate"] = (valid.groupby(valid_band)[TARGET].mean()
                                    .reindex(band_table.index))
band_table.round(4)

# %%
score_valid = pd_to_score(pd_valid, scale)
old_score = np.clip((900 - pd_valid * 600).astype(int), 300, 900)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
axes[0].hist(old_score, bins=60, color=REFERENCE, edgecolor="white", linewidth=0.3)
axes[0].axvline(750, color="#191919", linewidth=1)
axes[0].set_title(f"Old map int(900 − 600·PD): {np.mean(old_score >= 750):.1%} score ≥ 750")
axes[1].hist(score_valid, bins=60, color=PRIMARY, edgecolor="white", linewidth=0.3)
for b, color in zip(bands[:-1], SERIES[2:5]):
    axes[1].axvline(b["score_min"], color=color, linewidth=1.5,
                    label=f"{b['name']}: score ≥ {b['score_min']:.0f}")
axes[1].set_title(f"Risk Score (PDO {pdo:g}, 600 at odds {anchor_odds:.2f}:1)")
axes[1].legend(fontsize=7, loc="upper left")
for ax in axes:
    ax.set_xlabel("score")
axes[0].set_ylabel("validation applicants")
fig.tight_layout()
save(fig, "score_distribution")
plt.show()
print(f"old map: share of validation applicants scoring >= 750: {np.mean(old_score >= 750):.4f}")
print(f"validation Risk Score: 1st pct {np.percentile(score_valid, 1):.1f}, "
      f"median {np.median(score_valid):.1f}, 99th pct {np.percentile(score_valid, 99):.1f}")

# %% [markdown]
# **The scorecard as a points table.** Because the model is a WoE logistic regression and
# Platt calibration is linear, the Risk Score (before clipping) is a sum of points:
# base points plus, for each feature, points = −factor · a · coefficient · WoE of the bin the
# applicant falls in.

# %%
woe_step, lr_step = chosen.named_steps["preprocessor"], chosen.named_steps["model"]
coefs = dict(zip(FEATURES, lr_step.coef_[0]))
base_points = scale.offset - scale.factor * (calibrator.a * lr_step.intercept_[0] + calibrator.b)
points = pd.concat({
    f: woe_step.bin_tables_[f].assign(points=-scale.factor * calibrator.a * coefs[f]
                                      * woe_step.bin_tables_[f]["woe"])
    for f in FEATURES
}, names=["feature", "row"]).reset_index(level="row", drop=True)
points = points[["bin", "count", "default_rate", "woe", "points"]]
points.to_csv(REPORTS / "scorecard_points.csv")

woe_valid = woe_step.transform(valid[FEATURES])
summed = base_points + sum(-scale.factor * calibrator.a * coefs[f] * woe_valid[f]
                           for f in FEATURES)
print(f"base points {base_points:.2f}; max |points total - unclipped Risk Score| on validation: "
      f"{np.abs(summed - pd_to_score(pd_valid, scale, clip=False)).max():.2e}")
points.loc[["Age", "Income", "EmploymentType"]].round(3)

# %% [markdown]
# **Scaling decision: PDO = 80, anchored at 600 for odds 7.6115:1.** Every PDO candidate keeps
# the 1st–99th percentile of validation PDs inside [300, 900]; the largest, 80, spreads them
# over 401.0–842.4 (median 631.7), using most of the range without clipping typical
# applicants. **Every 80 points doubles the odds of repayment.**
#
# Score cut-offs follow from t\*: *Approve – standard pricing* from 592.99 (PD ≤ 0.1225, 64.67%
# of validation applicants, 6.62% default rate), *Approve – risk-based pricing* from 495.64
# (PD ≤ 0.245, 26.45%, 16.49%), *Refer to manual review* from 428.41 (PD ≤ 0.3675, 6.84%,
# 29.50%), *Decline* below (2.03%, 46.87%). Default rates rise steeply across bands, so the
# bands mean something. Under the old linear map 91.71% of applicants scored ≥ 750 and
# landed in the top band.
#
# The points table reproduces the unclipped Risk Score to 2.84e-13 points: a loan officer can
# score an application by hand (base 599.72 points; e.g. age ≤ 23 costs 86.959 points, age
# over 64 adds 114.624, income ≤ 28,434 costs 94.817).

# %% [markdown]
# ## 8. Final evaluation on the test split (items 8, 14b)
#
# Everything is now fixed: features (section 2), model (section 4), calibration (section 5),
# threshold (section 6), score scale and bands (section 7). The test split is scored **once**,
# here. Nothing below feeds back into a choice.
#
# Every candidate model is reported for context: the chosen scorecard with its Platt
# calibration, the others with their own probabilities. PR-AUC is shown next to its
# random-score baseline, the test default rate.

# %%
y_test = test[TARGET].to_numpy()
pd_test = calibrator.predict(margin(chosen, test[FEATURES]))
test_rows = []
for name, pipe in candidates.items():
    p = pd_test if name == chosen_name else pipe.predict_proba(test[FEATURES])[:, 1]
    test_rows.append({"model": name + (" (chosen, calibrated)" if name == chosen_name else ""),
                      **score_metrics(y_test, p)})
test_table = pd.DataFrame(test_rows).set_index("model")
chosen_test_auc = test_table.filter(like="chosen", axis=0)["roc_auc"].iloc[0]
print(f"test AUC gap, best model minus chosen scorecard: "
      f"{test_table['roc_auc'].max() - chosen_test_auc:.4f}")
test_table

# %%
from credit_risk.metrics import gains_table, threshold_metrics

test_metrics = score_metrics(y_test, pd_test)
at_threshold = threshold_metrics(y_test, pd_test, t_star)
test_curve = profit_curve(y_test, pd_test, test, thresholds=[t_star, 1.0], **DEFAULT_ASSUMPTIONS)
at_threshold["profit"] = float(test_curve["profit"].iloc[0])
at_threshold["profit_approve_all"] = float(test_curve["profit"].iloc[1])
at_threshold["profit_vs_approve_all"] = at_threshold["profit"] - at_threshold["profit_approve_all"]
print(f"confusion matrix at t* = {t_star} (positive = declined as a predicted default):")
print(pd.DataFrame([[at_threshold["tn"], at_threshold["fp"]],
                    [at_threshold["fn"], at_threshold["tp"]]],
                   index=["actual good", "actual default"],
                   columns=["approved", "declined"]))
pd.Series(at_threshold).drop(["tn", "fp", "fn", "tp"]).to_frame("test")

# %%
gains = gains_table(y_test, pd_test, n=10)
gains.to_csv(REPORTS / "gains_table.csv", index=False)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot(np.r_[0, gains["cum_count_share"]], np.r_[0, gains["cum_capture_rate"]],
        marker="o", color=PRIMARY, label="chosen model")
ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--", label="random")
ax.set_xlabel("share of applicants, highest PD first")
ax.set_ylabel("share of all defaults captured")
ax.set_title("Cumulative gains on test")
ax.legend(loc="lower right")
save(fig, "gains")
plt.show()
gains.round(4)

# %% [markdown]
# **Test results (chosen scorecard, calibrated).** ROC-AUC 0.7251, Gini 0.4502, KS 0.3282,
# PR-AUC 0.2827 against a 0.1161 baseline, Brier 0.0941, log loss 0.3236, ECE 0.0033.
#
# - Test AUC is a little *higher* than validation AUC (0.7194): ordinary sampling variation
#   between two splits of 51,070 rows, not a sign of a problem, and not used for anything.
# - **On test the tuned XGBoost is 0.0065 AUC ahead (0.7315), more than the 0.005 margin it
#   was 0.0049 behind on validation.** That does not change the choice: the selection rule
#   was applied on validation, and re-choosing after looking at test would turn the test set
#   into a second validation set and bias every number reported here. It is recorded as
#   information for the next model review: the gap is small but consistent, and XGBoost is
#   the challenger to watch.
# - At t\* = 0.245: 90.77% of test applicants approved; the default rate among approved loans
#   is 9.41% (portfolio 11.61%). 26.49% of defaulters are declined (recall), and 33.34% of
#   declined applicants would have defaulted (precision): with defaults this hard to separate,
#   the profit-maximising policy declines only the clearest risks.
# - Realised profit on test at t\*: 452.94M against 393.12M for approving everyone
#   (+59.81M), in line with validation.
# - **Gains:** the riskiest 10% of applicants contain 28.19% of all defaults (lift 2.8191) and
#   the riskiest 30% contain 58.74%; the safest decile defaults at 2.70%.

# %% [markdown]
# ## 9. Fairness audit on test (item 13b)
#
# Dropped attributes can still be reflected in outcomes through the features that remain, so
# outcomes are audited by group for attributes in the model (Age, Education) and out of it
# (MaritalStatus, HasDependents). For each group: count, actual default rate, approval rate at
# t\*, the share of *good* applicants approved (equal opportunity), and the default rate among
# approved applicants. The **adverse impact ratio** (lowest approval rate ÷ highest) is
# flagged below 0.8, the four-fifths rule.

# %%
from credit_risk.fairness import audit

approved_test = pd_test <= t_star
fairness = audit(test, {
    "age band": age_band(test["Age"]).values,
    "MaritalStatus": test["MaritalStatus"].values,
    "HasDependents": test["HasDependents"].values,
    "Education": test["Education"].values,
}, y_test, approved_test)
fairness.to_csv(REPORTS / "fairness.csv", index=False)
fairness.round(4)

# %%
attrs = fairness["attribute"].unique()
fig, axes = plt.subplots(1, len(attrs), figsize=(12, 3.8), sharey=True)
for ax, attr in zip(axes, attrs):
    part = fairness[fairness["attribute"] == attr]
    x = np.arange(len(part))
    ax.bar(x - 0.2, part["approval_rate"], width=0.38, color=PRIMARY, label="approval rate")
    ax.bar(x + 0.2, part["default_rate"], width=0.38, color=SERIES[1],
           label="actual default rate")
    ax.set_xticks(x)
    ax.set_xticklabels(part["group"], rotation=30, fontsize=7)
    air = part["adverse_impact_ratio"].iloc[0]
    ax.set_title(f"{attr}\nAIR {air:.3f}{' (below 0.8)' if air < 0.8 else ''}", fontsize=9)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
handles, labels = axes[0].get_legend_handles_labels()
fig.suptitle(f"Approval and default rates by group on test (approve PD ≤ {t_star})")
fig.tight_layout()
fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
save(fig, "fairness")
plt.show()
fairness.groupby("attribute", sort=False)[["adverse_impact_ratio", "flag_four_fifths"]].first()

# %% [markdown]
# **Interpretation.**
# - **Age is flagged.** Applicants under 25 are approved at 70.16% against 99.86% for 62+, an
#   adverse impact ratio of 0.7026, below 0.8. The flag is driven by risk the data does show:
#   under-25s default at 21.04% against 4.81% for 62+, and even the under-25s who are
#   approved default at 15.56%, so the uniform PD threshold is not approving young applicants
#   who are as safe as older ones. But the *good* young applicants pay for the model's errors:
#   only 75.04% of under-25s who would have repaid are approved, against 99.89% of 62+.
# - **Attributes removed from the model show no disparity:** MaritalStatus AIR 0.9942,
#   HasDependents 0.9969. As the EDA found, no remaining feature acts as a proxy for them.
#   Education, which is in the model, is at 0.9487.
# - **Is it justified?** Regulation B permits age in an empirically derived, statistically
#   sound system as long as applicants 62+ are not disadvantaged, which section 10 confirms.
#   A four-fifths flag is a prompt for review, not a verdict. In a real lender the next steps
#   would be: document the business justification (Age is the strongest feature, worth 0.0559
#   validation AUC); search for a less discriminatory alternative with similar accuracy (for
#   example, capping Age's points or routing under-25s near the threshold to manual review);
#   monitor approval rates by age band in production; and, because the data only contains
#   approved loans' outcomes in a real portfolio, use reject inference before trusting the
#   young-applicant default rates. On this synthetic data, the age effect was built in by the
#   generator.

# %% [markdown]
# ## 10. Explanations: global SHAP and the 62+ check on the final model (item 15)
#
# SHAP values from `credit_risk.explain` on 2,000 validation rows, summed per original
# feature and scaled into calibrated log-odds. For the scorecard they are exact:
# contribution = a · coefficient · (WoE of the applicant's bin − average WoE).

# %%
from credit_risk.explain import make_explainer, shap_by_feature

explainer = make_explainer(chosen)
shap_rows = valid[FEATURES].sample(2000, random_state=SEED)
contrib = shap_by_feature(chosen, explainer, shap_rows) * calibrator.a
fig = plt.figure()
shap.summary_plot(contrib.to_numpy(), shap_rows, feature_names=FEATURES, show=False,
                  plot_size=(8, 5.5))
plt.title("SHAP contributions on 2,000 validation applicants (calibrated log-odds)")
save(plt.gcf(), "shap_summary")
plt.show()

# %%
importance = contrib.abs().mean().sort_values(ascending=False).rename("mean |SHAP|")
iv_train = pd.Series(chosen.named_steps["preprocessor"].iv_, name="IV (train)")
ranks = pd.concat([importance, iv_train], axis=1)
ranks["SHAP rank"] = ranks["mean |SHAP|"].rank(ascending=False).astype(int)
ranks["IV rank"] = ranks["IV (train)"].rank(ascending=False).astype(int)
rank_rho = stats.spearmanr(ranks["mean |SHAP|"], ranks["IV (train)"]).statistic
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.barh(importance.index[::-1], importance.values[::-1], color=PRIMARY, height=0.6)
ax.set_xlabel("mean |contribution| (calibrated log-odds)")
ax.set_title("Global feature importance, validation")
ax.grid(axis="y", visible=False)
save(fig, "shap_importance")
plt.show()
print(f"Spearman rank correlation between mean |SHAP| and IV: {rank_rho:.4f}")
ranks.round(4)

# %%
age_final = contrib.loc[shap_rows["Age"] >= 62, "Age"]
age_final_all = (shap_by_feature(chosen, explainer, valid.loc[valid["Age"] >= 62, FEATURES])
                 ["Age"] * calibrator.a)
print(f"final model, all {len(age_final_all):,} validation applicants aged 62+: "
      f"mean Age contribution {age_final_all.mean():+.4f}, "
      f"largest {age_final_all.max():+.4f} (calibrated log-odds)")
assert age_final_all.max() <= 0, "Age raises the predicted risk of an applicant aged 62+"

# %% [markdown]
# **Explanations.** In the summary plot each dot is an applicant; the scorecard's contributions
# are steps (one value per bin), so they stack in columns. Categorical features have no
# numeric order and are drawn in grey.
# - The mean-|SHAP| ranking agrees closely with the IV ranking from EDA (Spearman rank
#   correlation 0.9835). Age is first on both (0.4975 log-odds; IV 0.2875).
# - The two disagree on Income: second by IV but fourth by SHAP. IV rewards a large
#   separation anywhere, and Income's effect is concentrated in the lowest-income decile, so
#   it matters a lot for a few applicants and little for most; mean |SHAP| averages over all
#   applicants. MonthsEmployed is the reverse: a steady effect across its whole range.
# - LoanTerm contributes 0.0001 on average, consistent with its near-zero IV and coefficient.
# - **62+ check on the final model:** for all 7,806 validation applicants aged 62+, Age's
#   contribution is negative (mean −0.8295, largest −0.7567 calibrated log-odds). Age never
#   raises an older applicant's predicted risk. Because the scorecard's Age effect is a
#   monotone WoE step function, this holds for every applicant aged 62 or over, not just for
#   the sample.

# %% [markdown]
# ## 11. Stability: PSI (item 14b)
#
# Population stability index, PSI = Σ (actual% − expected%) · ln(actual% / expected%) over
# bins of the expected (training) distribution. Reading: < 0.1 stable, 0.1–0.25 monitor,
# > 0.25 investigate.
#
# (i) Train vs test score PSI should be close to 0 (random split) and shows the code works.
# (ii) A **simulated drift** on a copy of test: Income × 0.8 and CreditScore − 30.

# %%
from credit_risk.metrics import psi, psi_reading

score_train = pd_to_score(calibrator.predict(margin(chosen, train[FEATURES])), scale)
score_test = pd_to_score(pd_test, scale)
score_edges = np.quantile(score_train, np.linspace(0, 1, 11)[1:-1])
score_psi = psi(score_train, score_test, edges=score_edges)
print(f"Risk Score PSI, train vs test: {score_psi:.6f} ({psi_reading(score_psi)})")


def feature_psi(expected: pd.DataFrame, actual: pd.DataFrame) -> pd.Series:
    out = {}
    for f in FEATURES:
        if f in NUMERIC:
            out[f] = psi(expected[f], actual[f])
        else:  # categorical: one bin per training level
            levels = {lvl: i for i, lvl in enumerate(sorted(expected[f].unique()))}
            out[f] = psi(expected[f].map(levels), actual[f].map(levels).fillna(-1),
                         edges=np.arange(len(levels) - 1) + 0.5)
    return pd.Series(out)


drifted = test.copy()
drifted["Income"] = (drifted["Income"] * 0.8).round().astype(int)
drifted["CreditScore"] = drifted["CreditScore"] - 30
score_drift = pd_to_score(calibrator.predict(margin(chosen, drifted[FEATURES])), scale)
psi_table = pd.DataFrame({
    "PSI test vs train": feature_psi(train, test),
    "PSI drifted test vs train": feature_psi(train, drifted),
})
psi_table.loc["Risk Score"] = [score_psi, psi(score_train, score_drift, edges=score_edges)]
psi_table["reading after drift"] = psi_table["PSI drifted test vs train"].map(psi_reading)
psi_table.round(5)

# %% [markdown]
# **Stability.**
# - Train vs test: Risk Score PSI 0.000151 and every feature PSI at most 0.00045, all
#   "stable", as expected for a random split; the code works.
# - Simulated drift: Income × 0.8 gives an Income PSI of 2.3603 ("investigate"); CreditScore
#   − 30 gives 0.06805 (still "stable": a 30-point shift is small against CreditScore's
#   range). The **Risk Score PSI is only 0.01812**: a large shift in one input can
#   leave the score distribution looking stable when that input's effect is concentrated in
#   one region (Income matters mostly in its lowest decile). Production monitoring therefore
#   tracks every feature's PSI as well as the score's. The training score decile edges and
#   each feature's reference distribution are saved in the model metadata for that.

# %% [markdown]
# ## 12. Save the model, its metadata and the reports
#
# `artifacts/model.joblib` is the fitted scorecard pipeline (uncalibrated; the Platt
# parameters are in the metadata). `artifacts/model_meta.json` holds everything else the app
# and monitoring need. After this notebook runs, regenerate the app's form with
# `python scripts/build_feature_schema.py`, which reads the dropped features from the metadata.

# %%
import os
import subprocess

import joblib
from sklearn.model_selection import cross_val_score

cv_chosen = cross_val_score(make_scorecard(), X_train, y_train, scoring="roc_auc",
                            cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
print(f"chosen model, 3-fold CV AUC on train: {cv_chosen.mean():.4f} ± {cv_chosen.std():.4f}")

git_env = {k: v for k, v in os.environ.items() if not k.startswith("Malloc")}
git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, env=git_env,
                         capture_output=True, text=True).stdout.strip() or "nogit"
now = datetime.now(timezone.utc)
woe_step, lr_step = chosen.named_steps["preprocessor"], chosen.named_steps["model"]


def jsonable(d):
    return json.loads(pd.Series(d).to_json()) if isinstance(d, dict) else d


feature_reference = {}
for f in FEATURES:
    if f in NUMERIC:
        feature_reference[f] = {"type": "numeric", "decile_edges":
                                np.quantile(train[f], np.linspace(0, 1, 11)[1:-1]).tolist()}
    else:
        feature_reference[f] = {"type": "categorical", "level_shares":
                                train[f].value_counts(normalize=True).sort_index().to_dict()}

meta = {
    "model_version": f"{now:%Y%m%d}-{git_sha}",
    "trained_at": now.isoformat(timespec="seconds"),
    "data": {**data_info, "split": {**SPLIT_FRACTIONS, "seed": SEED, "stratified": True},
             "split_rows": {"train": len(train), "valid": len(valid), "test": len(test)}},
    "features": FEATURES,
    "dropped_features": dropped_features,
    "model": {
        "type": "WoE scorecard",
        "estimator": "LogisticRegression",
        "pipeline": "Pipeline(preprocessor=WoEBinner, model=LogisticRegression)",
        "params": {"woe": woe_step.get_params(), "logistic": {
            k: v for k, v in lr_step.get_params().items() if k in ("C", "max_iter", "solver")}},
        "coefficients": dict(zip(FEATURES, map(float, lr_step.coef_[0]))),
        "intercept": float(lr_step.intercept_[0]),
        "cv_auc_mean": float(cv_chosen.mean()),
        "cv_auc_std": float(cv_chosen.std()),
        "selection": {
            "rule": "highest validation AUC unless a simpler model (logistic or WoE "
                    "scorecard) is within 0.005 AUC",
            "valid_auc": selection["roc_auc"].to_dict(),
            "chosen": chosen_name,
            "runner_up": {"name": "XGBoost, tuned", "params": best_params,
                          "cv_auc_mean": cv_auc_mean, "cv_auc_std": cv_auc_std},
        },
    },
    "calibration": calibrator.to_dict(),
    "score_scaling": scale.to_dict(),
    "decision": {
        "threshold_pd": t_star,
        "assumptions": DEFAULT_ASSUMPTIONS,
        "sensitivity": sensitivity.to_dict(orient="records"),
        "bands": bands,
    },
    "metrics": {
        "valid": {**valid_metrics, **{k: v for k, v in
                                      threshold_metrics(y_valid, pd_valid, t_star).items()}},
        "test": {**test_metrics, **at_threshold},
    },
    "monitoring": {"score_decile_edges": score_edges.tolist(),
                   "feature_reference": feature_reference},
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                 "xgboost": xgboost.__version__, "shap": shap.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__},
}

ARTIFACTS.mkdir(exist_ok=True)
joblib.dump(chosen, ARTIFACTS / "model.joblib")
(ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
report = {
    "model_version": meta["model_version"],
    "chosen_model": chosen_name,
    "threshold_pd": t_star,
    "test": {"chosen": {**test_metrics, **at_threshold},
             "all_models": test_table.to_dict(orient="index")},
    "valid": {"chosen": meta["metrics"]["valid"]},
}
(REPORTS / "metrics.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
pd.DataFrame(comparison_rows).to_csv(REPORTS / "model_comparison.csv", index=False)
print("saved:", ", ".join(str(p.relative_to(ROOT)) for p in [
    ARTIFACTS / "model.joblib", ARTIFACTS / "model_meta.json", REPORTS / "metrics.json",
    REPORTS / "model_comparison.csv", REPORTS / "gains_table.csv", REPORTS / "fairness.csv",
    REPORTS / "scorecard_points.csv"]))
