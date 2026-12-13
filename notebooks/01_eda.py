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
# # 01 · Exploratory data analysis: Loan_default.csv
#
# **Data provenance.** The file is the public *Loan Default Prediction Dataset* published on
# Kaggle (18 columns: a loan identifier, 16 applicant and loan attributes, and a binary
# `Default` target). The dataset ships without a data dictionary, a collection date, a
# country or a currency, and it is **very likely synthetic**: section 6 below gives the
# evidence. Conclusions about real borrowers should not be drawn from it; the value of
# this project is the method.
#
# The cell below records the exact file used (SHA-256 and row count), so every number in
# this notebook can be traced to it.
#
# **What uses which data.** Data-quality checks and marginal distributions (sections 1–2)
# use the full file. Everything that looks at the target (sections 3, 5, 6) uses the
# **training split only** (60%, stratified, seed 42), so nothing learned here comes from
# the validation or test rows used later to choose and evaluate the model.

# %%
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from credit_risk.data import (
    CATEGORICAL, DATA_PATH, ID_COLUMN, NUMERIC, TARGET, load_data, sha256_of, split_data,
)
from credit_risk.plotting import DIVERGING, PRIMARY, REFERENCE, SEQUENTIAL, apply_style, save
from credit_risk.woe import WoEBinner

apply_style()
pd.set_option("display.width", 140, "display.precision", 4)

df = load_data()
train = split_data(df).train
provenance = {
    "file": DATA_PATH.name,
    "sha256": sha256_of(DATA_PATH),
    "rows": len(df),
    "columns": df.shape[1],
    "train_rows": len(train),
    "python": platform.python_version(),
    "pandas": pd.__version__,
}
pd.Series(provenance)

# %% [markdown]
# ## 1. Shape, types, missing values, duplicates and the target rate

# %%
pd.DataFrame({"dtype": df.dtypes.astype(str), "nulls": df.isna().sum(),
              "distinct": df.nunique()})

# %%
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


k, n = int(df[TARGET].sum()), len(df)
lo, hi = wilson_ci(k, n)
quality = pd.Series({
    "rows": n,
    "null cells": int(df.isna().sum().sum()),
    "duplicate rows": int(df.duplicated().sum()),
    "duplicate rows ignoring LoanID": int(df.drop(columns=ID_COLUMN).duplicated().sum()),
    "duplicate LoanIDs": int(df[ID_COLUMN].duplicated().sum()),
    "defaults": k,
    "default rate": round(k / n, 4),
    "95% CI low": round(lo, 4),
    "95% CI high": round(hi, 4),
    "negatives per positive": round((n - k) / k, 2),
}, dtype=object)
quality

# %% [markdown]
# **Takeaway.** No missing values and no duplicate rows or identifiers, so no imputation or
# de-duplication is needed. About one applicant in nine defaults: the classes are imbalanced
# but not extremely so, and accuracy would be a misleading metric (always predicting
# "no default" scores about 88%).

# %% [markdown]
# ## 2. Univariate distributions

# %%
fig, axes = plt.subplots(3, 3, figsize=(11, 8))
for ax, col in zip(axes.flat, NUMERIC):
    ax.hist(df[col], bins=40, color=PRIMARY, edgecolor="white", linewidth=0.5)
    ax.set_title(col)
    ax.set_ylabel("rows")
fig.suptitle("Numeric features: distributions (all rows)")
fig.tight_layout()
save(fig, "eda_numeric_distributions")
plt.show()

# %%
df[NUMERIC].describe().T.assign(skew=df[NUMERIC].skew())

# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
for ax, col in zip(axes.flat, CATEGORICAL):
    counts = df[col].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=PRIMARY, width=0.6)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("rows")
axes.flat[-1].axis("off")
fig.suptitle("Categorical features: level counts (all rows)")
fig.tight_layout()
save(fig, "eda_categorical_counts")
plt.show()

# %%
level_shares = pd.DataFrame([
    {"feature": c, "levels": df[c].nunique(),
     "min share": df[c].value_counts(normalize=True).min(),
     "max share": df[c].value_counts(normalize=True).max(),
     "uniform share": 1 / df[c].nunique()}
    for c in CATEGORICAL
])
level_shares

# %% [markdown]
# **Takeaway.** Every numeric feature is flat between its minimum and maximum (skew near 0),
# with none of the right skew that real incomes and loan amounts show, and every
# categorical level is almost exactly equally common. No transformation for skew or
# outliers is needed; the flatness itself is a clue that the data is generated (section 6).

# %% [markdown]
# ## 3. Default rate by feature (training split)
#
# Numeric features are cut into deciles (`pd.qcut`; features with few distinct values get
# one bin per value). The grey line is the overall training default rate.

# %%
overall = train[TARGET].mean()


def rate_by_bin(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    x = frame[col]
    bins = pd.qcut(x, 10, duplicates="drop") if x.nunique() > 10 else x
    return (frame.groupby(bins, observed=True)[TARGET]
            .agg(rows="size", default_rate="mean").reset_index())


fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharey=True)
numeric_rates = {}
for ax, col in zip(axes.flat, NUMERIC):
    t = rate_by_bin(train, col)
    numeric_rates[col] = t
    ax.plot(range(len(t)), t["default_rate"], marker="o", color=PRIMARY)
    ax.axhline(overall, color=REFERENCE, linewidth=1, linestyle="--")
    ax.set_xticks(range(len(t)))
    edges = [iv.right if hasattr(iv, "right") else iv for iv in t[col]]
    labels = [f"{e:,.0f}" if abs(e) >= 100 else f"{e:g}" for e in edges]
    ax.set_xticklabels(labels, rotation=45, fontsize=7)
    ax.set_title(col)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
axes[1, 0].set_ylabel("default rate")
fig.suptitle(f"Default rate by decile (x labels: bin upper edge); dashed = overall {overall:.1%}")
fig.tight_layout()
save(fig, "eda_default_rate_numeric")
plt.show()

# %%
spread = pd.DataFrame([
    {"feature": c, "lowest bin rate": t["default_rate"].min(),
     "highest bin rate": t["default_rate"].max(),
     "ratio high/low": t["default_rate"].max() / t["default_rate"].min(),
     "spearman(bin, rate)": stats.spearmanr(range(len(t)), t["default_rate"]).statistic}
    for c, t in numeric_rates.items()
]).sort_values("ratio high/low", ascending=False, ignore_index=True)
spread

# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 5.5), sharey=True)
cat_rates = {}
for ax, col in zip(axes.flat, CATEGORICAL):
    t = train.groupby(col)[TARGET].agg(rows="size", default_rate="mean")
    cat_rates[col] = t
    ax.bar(t.index, t["default_rate"], color=PRIMARY, width=0.6)
    ax.axhline(overall, color=REFERENCE, linewidth=1, linestyle="--")
    for i, (r, n_) in enumerate(zip(t["default_rate"], t["rows"])):
        ax.text(i, r, f"{r:.1%}\nn={n_:,}", ha="center", va="bottom", fontsize=6.5)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
axes.flat[-1].axis("off")
axes[0, 0].set_ylabel("default rate")
fig.suptitle(f"Default rate by level (training split); dashed = overall {overall:.1%}")
fig.tight_layout()
save(fig, "eda_default_rate_categorical")
plt.show()

# %%
pd.concat({c: t for c, t in cat_rates.items()}, names=["feature", "level"])

# %% [markdown]
# **Takeaway.** Five numeric features carry most of the signal, and every one of them moves the
# default rate **monotonically**: from the lowest to the highest decile the rate falls from
# 21.30% to 4.82% with Age, and from 16.83% to 7.16% with MonthsEmployed, and rises from 5.61%
# to 19.15% with InterestRate and from 7.75% to 16.18% with LoanAmount. Income is the one
# curved relationship: the lowest-income decile defaults at 22.18%, after which the rate
# flattens out, reaching 8.91% in the top decile. CreditScore moves the rate only between 10.04% and 13.63%, and
# LoanTerm not at all (11.46%–11.67%). Among categoricals the largest gaps are
# EmploymentType (Full-time 9.46% vs Unemployed 13.49%), HasCoSigner (No 12.78% vs Yes 10.44%)
# and HasDependents (No 12.76% vs Yes 10.46%).

# %% [markdown]
# ## 4. Associations between features
#
# Spearman rank correlation for numeric pairs; Cramér's V (uncorrected) for categorical pairs.

# %%
spearman = df[NUMERIC].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(spearman, ax=ax, cmap=DIVERGING, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"fontsize": 7}, linewidths=2, linecolor="white", square=True,
            cbar_kws={"shrink": 0.7, "label": "Spearman ρ"})
ax.set_title("Spearman correlation, numeric features (all rows)")
save(fig, "eda_spearman")
plt.show()
off_diag = spearman.where(~np.eye(len(spearman), dtype=bool)).abs()
print(f"largest |rho| between two different numeric features: {off_diag.max().max():.4f}")


# %%
def cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))))


cv = pd.DataFrame([[cramers_v(df[a], df[b]) for b in CATEGORICAL] for a in CATEGORICAL],
                  index=CATEGORICAL, columns=CATEGORICAL)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cv, ax=ax, cmap=SEQUENTIAL, vmin=0, vmax=1, annot=True, fmt=".3f",
            annot_kws={"fontsize": 7}, linewidths=2, linecolor="white", square=True,
            cbar_kws={"shrink": 0.7, "label": "Cramér's V"})
ax.set_title("Cramér's V, categorical features (all rows)")
save(fig, "eda_cramers_v")
plt.show()
cv_off = cv.where(~np.eye(len(cv), dtype=bool))
print(f"largest Cramér's V between two different categorical features: {cv_off.max().max():.4f}")

# %% [markdown]
# **Takeaway.** The features are, to four decimal places, independent of one another: the
# largest Spearman |ρ| between two numeric features is 0.0047 and the largest Cramér's V
# between two categoricals is 0.0055. There is no multicollinearity to manage, and a feature
# dropped from the model cannot be reconstructed from the others (low proxy risk).

# %% [markdown]
# ## 5. Information value (training split)
#
# WoE binning from `credit_risk.woe` (up to 10 quantile bins, at least 5% of rows and one
# default per bin). Reading: < 0.02 useless, 0.02–0.1 weak, 0.1–0.3 medium, > 0.3 strong.

# %%
binner = WoEBinner().fit(train[NUMERIC + CATEGORICAL], train[TARGET])
iv = binner.iv_table()
iv.round(4)

# %%
colors = {"useless": "#c9c9c9", "weak": "#9cc3f0", "medium": PRIMARY, "strong": "#0b3d7a"}
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(iv["feature"][::-1], iv["iv"][::-1], color=[colors[s] for s in iv["strength"][::-1]],
        height=0.6)
for edge in (0.02, 0.1, 0.3):
    ax.axvline(edge, color=REFERENCE, linewidth=1, linestyle="--")
for y, (v, s) in enumerate(zip(iv["iv"][::-1], iv["strength"][::-1])):
    ax.text(v + 0.003, y, f"{v:.3f} ({s})", va="center", fontsize=7)
ax.set_xlabel("information value")
ax.set_title("Information value by feature (training split); dashed = 0.02 / 0.1 / 0.3")
ax.grid(axis="y", visible=False)
save(fig, "eda_information_value")
plt.show()

# %% [markdown]
# **Takeaway.** IV agrees with the decile plots: Age (0.287), InterestRate (0.172) and Income
# (0.120) are medium, MonthsEmployed (0.095), LoanAmount (0.074) and EmploymentType (0.020) are
# weak, and the other ten features are below the 0.02 "useless" line. No feature is "strong"
# (> 0.3), which already says the achievable separation is modest.

# %% [markdown]
# ## 6. Does the data look synthetic?
#
# Three checks where real lending data has well-known structure:
# 1. **Marginals.** Real incomes and loan amounts are right-skewed. Here: the
#    Kolmogorov–Smirnov distance of each numeric feature from a uniform distribution on its
#    observed range (0 = perfectly uniform).
# 2. **Correlations.** In real portfolios, credit score and interest rate are strongly
#    negatively related (riskier borrowers pay more), and income and loan amount positively.
# 3. **Shapes.** Real default-rate curves are noisy and often non-monotone; generated ones
#    tend to be smooth straight lines.

# %%
def ks_uniform(x: pd.Series) -> float:
    lo, hi = x.min(), x.max()
    return float(stats.kstest(x, "uniform", args=(lo, hi - lo)).statistic)


synthetic = pd.DataFrame({
    "ks_vs_uniform": {c: ks_uniform(df[c]) for c in NUMERIC if df[c].nunique() > 10},
    "skew": df[NUMERIC].skew(),
}).dropna()
synthetic

# %%
pairs = {
    ("CreditScore", "InterestRate"): "real data: strongly negative",
    ("Income", "LoanAmount"): "real data: positive",
    ("Income", "DTIRatio"): "real data: negative",
    ("CreditScore", "DTIRatio"): "real data: negative",
}
pd.DataFrame([{"pair": f"{a} vs {b}", "spearman": spearman.loc[a, b], "expectation": e}
              for (a, b), e in pairs.items()])

# %%
# Straightness of the strongest default-rate curves: R² of a straight line through the
# decile rates (1.0 = perfectly linear).
linearity = pd.Series({
    c: stats.linregress(range(len(t)), t["default_rate"]).rvalue ** 2
    for c, t in numeric_rates.items() if c in iv["feature"].head(5).tolist()
}, name="R² of linear fit to decile default rates")
linearity

# %% [markdown]
# **Verdict: the data is almost certainly generated.**
# - Every continuous feature is within a Kolmogorov–Smirnov distance of 0.0191 of a uniform
#   distribution on its range (Age, an integer feature, is the largest; the rest are at most
#   0.0084), and every |skew| is at most 0.0047. Real incomes and loan amounts are right-skewed.
# - Every categorical level share is within 0.0021 of exactly uniform
#   (e.g. Education 0.2488–0.2521 against 0.25; HasMortgage 0.5000/0.5000).
# - CreditScore and InterestRate have Spearman ρ = 0.0004; in real lending they are strongly
#   negative. Income and LoanAmount have ρ = −0.0009.
# - CreditScore, the strongest predictor in most real scorecards, has IV 0.012.
# - The default-rate curves are smooth straight lines: a linear fit through the decile rates
#   has R² of 0.965 (Age), 0.984 (LoanAmount), 0.991 (MonthsEmployed) and 0.982 (InterestRate);
#   Income (0.605) is curved but just as smooth.
#
# The pattern fits a generator that draws every feature independently and uniformly, then
# draws `Default` from a smooth function of a handful of them. Consequences: the AUC ceiling
# is modest (no strong feature), interactions are unlikely to add much (so a tree ensemble
# may barely beat logistic regression), and nothing learned here about *which* applicants
# default should be read as a fact about real borrowers.

# %% [markdown]
# ## 7. Findings that drive modelling
#
# 1. **Signal sits in five numeric features** (IV: Age 0.287, InterestRate 0.172, Income 0.120,
#    MonthsEmployed 0.095, LoanAmount 0.074) plus a weak EmploymentType (0.020). No feature is
#    strong, so expect only modest separation.
# 2. **Relationships are monotone and close to linear**, except Income, whose effect is
#    concentrated in the lowest decile (22.18% default; the top decile is 8.91%). A plain
#    logistic regression on raw Income will miss that curve; WoE binning or trees capture it.
#    Because features are independent and effects smooth, logistic baselines should come
#    close to XGBoost: the pre-registered "within 0.005 AUC" rule in `02_modeling` matters.
# 3. **InterestRate is the second-strongest feature but is not known when an application is
#    scored** (the lender sets it after assessing risk). In this data it is unrelated to
#    CreditScore (ρ = 0.0004), so it does not visibly encode a prior underwriting decision,
#    but it is dropped on availability grounds and its AUC cost measured in `02_modeling`.
# 4. **Age is the strongest feature**, and the default rate falls with age (21.30% in the
#    youngest decile, 4.82% in the oldest). Using it is allowed under Regulation B only if
#    applicants aged 62+ are not scored worse for their age; `02_modeling` checks this with SHAP.
# 5. **MaritalStatus (IV 0.007) and HasDependents (IV 0.013) carry little signal** and are
#    prohibited or near-prohibited bases, so dropping them costs almost nothing; features are
#    mutually independent (max |ρ| 0.0047, max Cramér's V 0.0055), so the rest of the model
#    cannot act as a proxy for them.
# 6. **Clean, flat, balanced inputs:** no nulls, no duplicates, |skew| ≤ 0.0047, 7.61
#    non-defaults per default. No imputation, outlier treatment or resampling is needed;
#    imbalance is handled with the decision threshold and imbalance-aware metrics instead.
