# 🏦 Industrial Credit Risk Assessment System

![Python](https://img.shields.io/badge/Python-3.11--3.13-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54-red?style=for-the-badge&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![SHAP](https://img.shields.io/badge/Explainable-AI-success?style=for-the-badge)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue?style=for-the-badge&logo=sqlite)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

An AI-powered **Credit Risk Assessment System** that predicts the probability of loan default using **Machine Learning**, applies **banking policy rules**, converts the calibrated probability into a **Risk Score** on a points-to-double-odds scale, and provides **SHAP-based explainability** for transparent lending decisions.

---

# 📌 Project Overview

Financial institutions must accurately evaluate the creditworthiness of loan applicants while maintaining transparency in their decision-making process.

The **Industrial Credit Risk Assessment System** leverages **Machine Learning** to estimate the probability of loan default using applicant financial, employment, and credit information. The calibrated probability of default is converted into a **Risk Score** (300–900, where every 80 points doubles the odds of repayment) and a risk band tied to a profit-maximising approval threshold, followed by rule-based validation using predefined banking policies to generate the final lending decision.

To improve trust and interpretability, the system integrates **SHAP (SHapley Additive Explanations)**, allowing users to understand the contribution of every feature toward the final prediction.

The project demonstrates the practical application of **Artificial Intelligence** in the financial sector for **credit scoring**, **risk assessment**, and **decision support systems**.

---

# ✨ Features

- 🤖 Machine Learning-based loan default prediction
- 📈 Probability-based credit risk assessment
- 💳 Risk Score (PDO scale) and cost-based risk bands
- 🏦 Rule-based banking policy validation
- 🧠 SHAP Explainable AI visualization
- 📊 Interactive Streamlit dashboard
- 🗂 SQLite assessment history storage
- 📄 Professional PDF credit report generation
- 📉 Model explainability using SHAP Waterfall plots
- ⚡ Fast and user-friendly interface

---

# 🧠 System Workflow

```text
Applicant Details
        │
        ▼
Data Preprocessing
        │
        ▼
Machine Learning Model
        │
        ▼
Default Probability
        │
        ▼
Risk Score & Risk Band
        │
        ▼
Bank Policy Validation
        │
        ▼
Final Credit Decision
        │
        ▼
SHAP Explainability
        │
        ▼
PDF Report + Database Storage
```

---

# 🛠 Tech Stack

| Category | Technologies |
|----------|--------------|
| Language | Python |
| Machine Learning | WoE scorecard (scikit-learn logistic regression); XGBoost as tuned challenger |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Database | SQLite |
| Report Generation | ReportLab |
| Model Serialization | Joblib |

---

# ⚙️ Installation & Setup

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/abhijeetmishra2104/credit-risk-analysis.git

cd credit-risk-analysis
```

---

## 2️⃣ Create a Virtual Environment

Python 3.11–3.13 is supported (3.12 recommended). With [uv](https://docs.astral.sh/uv/),
which downloads Python 3.12 if needed:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Windows

```bash
python -m venv .venv

.venv\Scripts\activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Run the Application

```bash
streamlit run app.py
```

The application will open automatically in your browser.

---

# 📊 Model Explainability

The system uses **SHAP (SHapley Additive Explanations)** to interpret every prediction.

For each applicant, SHAP identifies:

- Features increasing default probability
- Features reducing default probability
- Overall contribution of every feature
- Transparent reasoning behind the final prediction

This improves the trustworthiness of AI-assisted lending decisions.

---

# 📄 Credit Report Generation

After every assessment, the system automatically generates a downloadable PDF report containing:

- Applicant Name
- Default Probability
- Risk Score
- Final Credit Decision
- Executive Summary
- System-generated Recommendation

---

# 💳 Credit Decision Logic

The final recommendation combines both:

- Machine Learning prediction
- Banking policy validation

Possible outcomes include:

- 🟢 Approve – standard pricing (PD ≤ 0.1225, Risk Score ≥ 593.00)
- 🔵 Approve – risk-based pricing (PD ≤ 0.245, Risk Score ≥ 495.64)
- 🟠 Refer to manual review (PD ≤ 0.3675, Risk Score ≥ 428.41)
- 🔴 Decline (above that, or any policy knock-out)

The band edges are 0.5×, 1× and 1.5× the approval threshold t\* = 0.245, chosen to maximise
profit on validation data (see Results).

---

# 📚 Data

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

---

# 📈 Results

Model: a weight-of-evidence (WoE) logistic **scorecard** with Platt calibration, chosen by a rule
fixed in advance (the simplest model within 0.005 validation AUC of the best; it was 0.0049
behind tuned XGBoost). Split: stratified 60/20/20 train/validation/test, seed 42. Every choice was
made on train or validation data; the **test split below was scored once**. Numbers are copied
from `reports/metrics.json` (model version `20261212-67cdefa`).

**Test set (51,070 applicants)**

| Model | ROC-AUC | Gini | KS | PR-AUC | Brier | Log loss | ECE |
|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.7240 | 0.4481 | 0.3335 | 0.2745 | 0.0945 | 0.3246 | 0.0050 |
| **WoE scorecard (chosen, calibrated)** | **0.7251** | **0.4502** | **0.3282** | **0.2827** | **0.0941** | **0.3236** | **0.0033** |
| XGBoost, original notebook settings | 0.7291 | 0.4583 | 0.3421 | 0.2900 | 0.0936 | 0.3220 | 0.0031 |
| XGBoost, tuned | 0.7315 | 0.4631 | 0.3465 | 0.2953 | 0.0933 | 0.3210 | 0.0035 |

PR-AUC of a random score is 0.1161 (the default rate).

**Decision policy at the profit-maximising threshold t\* = 0.245** (LGD 0.45, cost of funds 4%,
chosen on validation): 90.77% of test applicants approved, default rate among approved loans
9.41%, realised profit 59.81M above approving everyone (452.94M vs 393.12M, in the data's
currency units). Precision 0.3334 and recall 0.2649 for declined defaulters.

Fairness (test, four-fifths rule): the adverse impact ratio across age bands is 0.7026 and is
flagged; marital status (0.9942), dependents (0.9969) and education (0.9487) are not. Details and
the interpretation are in `notebooks/02_modeling`, section 9.

| Calibration (validation) | Profit curve (validation) | SHAP summary (validation) |
|---|---|---|
| ![calibration](reports/figures/calibration.png) | ![profit curve](reports/figures/profit_curve.png) | ![SHAP summary](reports/figures/shap_summary.png) |

Reproduce: `jupytext --to ipynb notebooks/02_modeling.py` then
`jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb`, then
`python scripts/build_feature_schema.py`.

---

# 🎯 Use Cases

- Commercial Banks
- NBFCs
- FinTech Companies
- Loan Approval Systems
- Credit Risk Assessment
- AI-powered Decision Support
- Financial Risk Analytics
- Academic Research

---

# 🚀 Future Improvements

- Real-time Banking API Integration
- Cloud Database Support
- Deep Learning Models
- User Authentication & Authorization
- Role-based Dashboard
- Docker Deployment
- Cloud Deployment (AWS / Azure / GCP)
- REST API Support
- Batch Credit Assessment

---

# 📂 Project Structure

```text
credit-risk-analysis/
│
├── app.py
├── Loan_default.csv
├── artifacts/            model.joblib, model_meta.json, feature_schema.json
├── notebooks/            01_eda (.py + executed .ipynb), 02_modeling (.py + .ipynb)
├── reports/              metrics.json, model_comparison.csv, fairness.csv, gains_table.csv, figures/
├── scripts/              build_feature_schema.py
├── src/credit_risk/      data, woe, metrics, models, scoring, economics, fairness, explain, policy, schema
├── tests/
├── requirements.txt
├── bank_logo.png
│
└── README.md
```

---

# 👨‍💻 Author

### **Abhijeet Mishra**

Full Stack Developer | Machine Learning Enthusiast | AI & Web3 Learner

🔗 GitHub:
https://github.com/abhijeetmishra2104

Repository:
https://github.com/abhijeetmishra2104/credit-risk-analysis

---

## ⭐ Support

If you found this project helpful, consider giving it a **⭐ Star** on GitHub. It helps others discover the project and supports future development.