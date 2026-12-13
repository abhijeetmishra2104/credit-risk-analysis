# Model card: credit risk WoE scorecard

Structure follows *Model Cards for Model Reporting* (Mitchell et al., 2019). Every number below
comes from `artifacts/model_meta.json`, `reports/metrics.json` or `reports/fairness.csv`, or is
quoted from the executed `notebooks/02_modeling.ipynb`.

## Model details

| | |
|---|---|
| Version | `20261213-9c13905` (`model_version` in `artifacts/model_meta.json`) |
| Trained | 2026-12-13 (UTC), by `python -m credit_risk.train --config configs/train.yaml` |
| Type | Weight-of-evidence (WoE) scorecard: `WoEBinner` (up to 10 quantile bins per numeric feature, minimum bin share 5%, rare categories under 1% merged) followed by scikit-learn `LogisticRegression` (C = 1.0, lbfgs) |
| Calibration | Platt scaling fitted on the validation split: calibrated log-odds = 0.995987 · margin − 0.004189 |
| Outputs | Probability of default (PD); Risk Score (300–900, 600 at the training base odds of repayment 7.6115:1, every 80 points doubles those odds); risk band; policy decision; top 3 SHAP reason codes |
| Inputs | 13 features: Age, Income, LoanAmount, CreditScore, MonthsEmployed, NumCreditLines, LoanTerm, DTIRatio, Education, EmploymentType, HasMortgage, LoanPurpose, HasCoSigner |
| Software | Python 3.12.16, scikit-learn 1.6.1, shap 0.51.0, pandas 2.2.3, numpy 2.2.6 |
| License | MIT (see `LICENSE`) |
| Author | Abhijeet Mishra |

The scorecard was chosen by a rule fixed before the comparison: take the highest validation AUC
unless a simpler model (logistic regression or the scorecard) is within 0.005. Tuned XGBoost had
the best validation AUC (0.7243); the scorecard was 0.0049 behind (0.7194) and was chosen.
XGBoost is the recorded challenger.

## Intended use

- **Intended:** a portfolio piece and teaching example showing a complete, auditable credit
  scoring workflow: leakage and fair-lending feature checks, calibration, a cost-based approval
  threshold, a points-based score, reason codes, an audit trail, a UI and a REST API.
- **Users:** reviewers of the code, students of credit risk modelling.
- **Out of scope:** any real lending, pricing, limit-setting, collections or marketing decision
  about a real person. The model is trained on a public dataset that is very likely synthetic,
  has not been validated on a real portfolio, and has not been through model-risk or legal
  review. Its outputs are decision support only.

## Training and evaluation data

- `Loan_default.csv`, the public *Loan Default Prediction Dataset* (Kaggle): 255,347 loans,
  default rate 11.61%, SHA-256 `1d7556a9…c24278` (full hash in the metadata).
- Stratified 60/20/20 split with seed 42: 153,207 training, 51,070 validation and 51,070 test
  rows. Every modelling choice was made on train or validation; the test split was scored once.
- The data has no dates, currency, country or data dictionary. `notebooks/01_eda` shows it is
  very likely synthetic: numeric features are almost exactly uniform and mutually independent.

## Metrics

Test split, 51,070 applicants (`reports/metrics.json`):

| Model | ROC-AUC | Gini | KS | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| **WoE scorecard (chosen, calibrated)** | **0.7251** | **0.4502** | **0.3282** | **0.2827** | **0.0941** | **0.0033** |
| Logistic regression (baseline) | 0.7240 | 0.4481 | 0.3335 | 0.2745 | 0.0945 | 0.0050 |
| XGBoost, tuned (challenger) | 0.7315 | 0.4631 | 0.3465 | 0.2953 | 0.0933 | 0.0035 |

PR-AUC of a random score is 0.1161 (the default rate). Validation ROC-AUC of the chosen model is
0.7194; 3-fold CV AUC on train is 0.7199 ± 0.0001. On test, XGBoost is 0.0065 AUC ahead; the
choice was not revisited after looking at test.

At the threshold t\* = 0.245 on test: 90.77% approved, default rate among approved 9.41%
(portfolio 11.61%), precision 0.3334 and recall 0.2649 for declining defaulters, realised profit
59.81M above approving everyone (in the data's own currency units).

**By group** (test, `reports/fairness.csv`; adverse impact ratio = lowest group approval rate
divided by the highest, flagged below 0.8):

| Attribute | Group | Default rate | Approval rate | Adverse impact ratio |
|---|---|---|---|---|
| Age band | under 25 | 21.04% | 70.16% | **0.7026 (flagged)** |
| Age band | 25–39 | 15.85% | 85.24% | |
| Age band | 40–61 | 8.19% | 97.81% | |
| Age band | 62+ | 4.81% | 99.86% | |
| Marital status (not a model input) | lowest / highest | 9.99%–12.71% | 90.44%–90.97% | 0.9942 |
| Has dependents (not a model input) | lowest / highest | 10.64%–12.58% | 90.63%–90.92% | 0.9969 |
| Education | lowest / highest | 10.40%–12.99% | 87.93%–92.68% | 0.9487 |

## Decision threshold and assumptions

- t\* = 0.245 maximises realised profit on the validation split over PD cut-offs from 0.01 to
  0.60. A good loan earns `LoanAmount × (InterestRate − cost of funds) × term/12 × 0.5`; a
  default loses `LGD × LoanAmount`.
- Assumptions: LGD 0.45 (Basel foundation-IRB, senior unsecured), cost of funds 4%, average
  balance factor 0.5, exposure at default = the full loan amount. Over LGD 0.30–0.60 and cost
  of funds 2–6%, t\* ranges from 0.155 to 0.325 (`decision.sensitivity` in the metadata).
- Bands: PD ≤ 0.1225 (Risk Score ≥ 593.00) *Approve – standard pricing*; ≤ 0.245 (≥ 495.64)
  *Approve – risk-based pricing*; ≤ 0.3675 (≥ 428.41) *Refer to manual review*; above that
  *Decline*. A policy knock-out (loan amount above 5× annual income) declines regardless.

## Ethical considerations

- **Excluded attributes.** `MaritalStatus` is a prohibited basis under the US Equal Credit
  Opportunity Act / Regulation B and was dropped. `HasDependents` is a close proxy for
  familial status with no sound credit rationale and was dropped. `InterestRate` was dropped as
  leakage: the lender sets it after assessing risk, so it does not exist when an application is
  scored.
- **Age.** Regulation B allows age in an empirically derived, statistically sound system if
  applicants aged 62+ are not scored worse because of their age. The rule was fixed in
  advance and is enforced again on every retrain by `credit_risk.train`: on the final model,
  Age's contribution for all 7,806 validation applicants aged 62+ is negative (mean −0.8295,
  largest −0.7567 calibrated log-odds).
- **Adverse impact.** The age-band approval ratio of 0.7026 fails the four-fifths rule. It
  reflects default rates in the data (under-25s 21.04% against 4.81% for 62+), but good
  applicants under 25 are approved at 75.04% against 99.89% for 62+. A real lender would need a
  documented business justification, a search for a less discriminatory alternative, and
  production monitoring by age band.
- **Explanations.** Reason codes are exact SHAP values of a linear model in calibrated log-odds
  space; they add up to the PD shown, so the adverse-action reasons match the decision.
- **Privacy.** The app stores applicant inputs for audit, shows each browser session only its
  own history, and never writes reports to disk; the API does not store or log request bodies.

## Caveats and recommendations

- The data is very likely synthetic, so results show the method, not facts about borrowers.
- No time dimension: there is no out-of-time validation, and drift can only be simulated. PSI
  reference distributions for the score and every feature are stored under `monitoring` in the
  metadata for production use.
- The data contains outcomes for every applicant. A real portfolio only has outcomes for
  approved loans, so reject inference would be needed.
- LGD, cost of funds and the balance factor are assumptions, not estimates; t\* moves with
  them (see the sensitivity table).
- Money columns are in the file's own, unstated currency units.
