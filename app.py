import json
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import shap
import sqlite3
import matplotlib.pyplot as plt

from credit_risk.config import get_settings
from credit_risk.predict import CreditRiskModel, ValidationError
from credit_risk.report import build_pdf, safe_filename
from credit_risk.schema import NAME_MAX_LENGTH, features_in_section, validate_applicant_name

# ---------------- PATHS ----------------
# Absolute paths from credit_risk.config (environment variables override them),
# so the app runs from any working directory.
SETTINGS = get_settings()
ARTIFACTS_DIR = SETTINGS.artifacts_dir
DB_PATH = SETTINGS.db_path

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Industrial Credit Risk System", layout="wide")

# ---------------- LOAD MODEL ----------------
# Streamlit reruns this script on every widget change, so loading is cached.
# cache_data: plain JSON, copied for each caller. cache_resource: one shared
# model and one DB connection per process. The model's cache key includes the
# artifacts path and model_version, so a retrained model is picked up.
@st.cache_data
def load_metadata(artifacts_dir: str) -> dict:
    return json.loads((Path(artifacts_dir) / "model_meta.json").read_text(encoding="utf-8"))


@st.cache_resource
def load_assessment_model(artifacts_dir: str, model_version: str) -> CreditRiskModel:
    """Scorecard, calibration, score scale, bands, schema and explainer, from
    artifacts/ (written by python -m credit_risk.train). Every assessment goes
    through model.assess(), the same path the API uses."""
    model = CreditRiskModel.load(artifacts_dir)
    if model.version != model_version:
        raise RuntimeError(f"artifacts changed while loading: {model.version} != {model_version}")
    return model


model = load_assessment_model(str(ARTIFACTS_DIR),
                              load_metadata(str(ARTIFACTS_DIR))["model_version"])
schema = model.schema


# ---------------- DATABASE ----------------
@st.cache_resource
def get_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    # New table: the old "history" table stored the retired linear 300-900 score.
    conn.execute("""
    CREATE TABLE IF NOT EXISTS assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        probability_of_default REAL,
        risk_score INTEGER,
        decision TEXT,
        model_version TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    return conn


conn = get_connection(str(DB_PATH))

SCORE_PDO = f"{model.scoring.scale.pdo:g}"
LABELS = model.labels


def format_value(value):
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def reason_text(factor):
    """One reason code in plain language, e.g. 'Age (years) = 22 raised the risk'."""
    return (f"{factor['label']} = {format_value(factor['value'])} "
            f"raised the estimated risk (+{factor['contribution']:.2f} log-odds)")


def waterfall_figure(explanation):
    """SHAP waterfall with readable labels and the applicant's raw values."""
    values = [v.item() if hasattr(v, "item") else v for v in explanation["value"]]
    shap.plots.waterfall(
        shap.Explanation(
            values=explanation["contribution"].to_numpy(),
            base_values=explanation.attrs["base_value"],
            data=np.array([format_value(v) for v in values], dtype=object),
            feature_names=[LABELS.get(f, f) for f in explanation["feature"]],
        ),
        max_display=len(explanation),
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    plt.close(fig)  # Streamlit renders it; do not keep it in pyplot's global state
    return fig


# ---------------- UI ----------------
st.title("🏦 Industrial Credit Risk Assessment System")
st.caption("WoE scorecard • Calibrated PD • Cost-based risk bands • SHAP explanations")

name = st.text_input("Applicant Name", max_chars=NAME_MAX_LENGTH).strip()
name_errors = validate_applicant_name(name)
if name and name_errors:
    st.error("\n".join(name_errors))

SECTION_TITLES = {
    "personal": "👤 Personal Details",
    "loan": "💰 Loan Details",
    "credit": "🧾 Credit & Employment Details",
}


def feature_widget(feature):
    """Render the input for one schema feature, typed and bounded by the training data."""
    key = f"feat_{feature['name']}"
    help_text = feature.get("help", "")
    if feature["widget"] == "select":
        options = feature["options"]
        return st.selectbox(
            feature["label"],
            options,
            index=options.index(feature["default"]),
            help=help_text,
            key=key,
        )
    # Streamlit infers int or float from the argument types, so cast all four
    # to the training dtype: an all-int call would make DTIRatio integer-only.
    cast = float if feature["dtype"].startswith("float") else int
    return st.number_input(
        feature["label"],
        min_value=cast(feature["min"]),
        max_value=cast(feature["max"]),
        value=cast(feature["default"]),
        step=cast(feature["step"]),
        format=feature.get("format"),
        help=f"{help_text} Training data range: {feature['min']}–{feature['max']}.",
        key=key,
    )


input_data = {}
for section in schema["sections"]:
    st.markdown("---")
    st.subheader(SECTION_TITLES[section])
    for feature in features_in_section(schema, section):
        input_data[feature["name"]] = feature_widget(feature)

# ---------------- ASSESS ----------------
assess_clicked = st.button(
    "🔍 Assess Credit Risk",
    disabled=bool(name_errors),
    help="Enter a valid applicant name first." if name_errors else None,
)
if assess_clicked:
    if name_errors:  # the button is disabled, but never assess without a valid name
        st.error("\n".join(name_errors))
        st.stop()

    # Validation, calibrated PD, Risk Score, knock-outs, band and reason codes
    try:
        assessment = model.assess(input_data)
    except ValidationError as err:
        st.error(str(err))
        st.stop()
    prob, risk_score = assessment.pd, assessment.score

    # Save history
    conn.execute(
        "INSERT INTO assessments (name, probability_of_default, risk_score, decision, "
        "model_version) VALUES (?, ?, ?, ?, ?)",
        (name, prob, risk_score, assessment.decision, assessment.model_version)
    )
    conn.commit()

    st.markdown("---")
    st.subheader("📊 Credit Assessment Result")

    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of default", f"{prob:.1%}")
    c2.metric("Risk Score", risk_score,
              help=f"300–900. Every {SCORE_PDO} points doubles the odds of repayment; "
                   "600 is the portfolio's average odds.")
    # Box colour follows severity: success / info / warning / error
    getattr(c3, assessment.severity)(assessment.decision)
    if assessment.reasons:
        c3.markdown(
            "**Policy knock-out reasons:**\n"
            + "\n".join(f"- {reason}" for reason in assessment.reasons)
        )

    st.markdown("---")
    st.subheader("🧠 Why this result (SHAP)")

    # Exact per-feature contributions; base value + contributions = this
    # applicant's calibrated log-odds of default.
    st.pyplot(waterfall_figure(model.explanation(input_data)))
    st.caption(
        "Bars are contributions to the log-odds of default, from the average applicant "
        "(base) to this applicant. Red bars raise the estimated risk, blue bars lower it."
    )

    if not assessment.top_risk_factors:
        st.markdown("**No input raised the risk above the average applicant.**")
    else:
        st.markdown(
            "**Main factors that raised the risk** (reason codes):\n"
            + "\n".join(f"{i}. {reason_text(factor)}"
                        for i, factor in enumerate(assessment.top_risk_factors, 1))
        )

    st.markdown("---")
    # Built in memory: user input never becomes a file path on the server.
    st.download_button(
        "📄 Download Credit Report",
        data=build_pdf(assessment, name, logo_path=SETTINGS.logo_path),
        file_name=safe_filename(name),
        mime="application/pdf",
    )

# ---------------- HISTORY ----------------
st.markdown("---")
st.subheader("🗂 Assessment History")
history = pd.read_sql("SELECT * FROM assessments ORDER BY timestamp DESC", conn)
st.dataframe(history)
