"""Feature schema: generated from the training data and used to build the app form."""

import importlib.util

import joblib
import pytest

from conftest import ROOT, SCHEMA_PATH
from credit_risk.schema import (
    defaults,
    feature_names,
    load_schema,
    to_model_frame,
    validate_inputs,
)


@pytest.fixture(scope="module")
def schema():
    return load_schema(SCHEMA_PATH)


@pytest.fixture(scope="module")
def model():
    return joblib.load(ROOT / "credit_model.pkl")


def _feature(schema, name):
    return next(f for f in schema["features"] if f["name"] == name)


# --- Schema agrees with the model and the data ---------------------------------

def test_schema_matches_model(schema, model):
    assert feature_names(schema) == list(model.feature_names_in_)


@pytest.mark.slow
def test_schema_dtypes_match_training_data(schema, training_df):
    assert {f["name"]: f["dtype"] for f in schema["features"]} == {
        c: str(t) for c, t in training_df.drop(columns=["Default"]).dtypes.items()
    }


@pytest.mark.slow
def test_schema_file_is_up_to_date_with_training_data(schema, training_df):
    """Regenerating from the CSV gives the committed schema (apart from its timestamp)."""
    spec = importlib.util.spec_from_file_location(
        "build_feature_schema", ROOT / "scripts" / "build_feature_schema.py"
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    fresh = builder.build_schema(training_df, ROOT / "Loan_default.csv")
    assert fresh == {**schema, "generated_at": None}


def test_numeric_defaults_lie_inside_training_range(schema):
    for f in schema["features"]:
        if "min" in f:
            assert f["min"] <= f["default"] <= f["max"], f["name"]


def test_select_defaults_are_options(schema):
    for f in schema["features"]:
        if f["widget"] == "select":
            assert f["default"] in f["options"], f["name"]


def test_loan_term_is_a_select_of_training_terms(schema):
    term = _feature(schema, "LoanTerm")
    assert term["widget"] == "select"
    assert term["options"] == [12, 24, 36, 48, 60]


def test_float_features_have_float_bounds_and_two_decimal_step(schema):
    for name in ("DTIRatio", "InterestRate"):
        f = _feature(schema, name)
        assert all(isinstance(f[k], float) for k in ("min", "max", "default", "step")), name
        assert f["step"] == 0.01 and f["format"] == "%.2f"


def test_money_fields_are_in_plain_training_units(schema):
    loan, income = _feature(schema, "LoanAmount"), _feature(schema, "Income")
    assert (loan["min"], loan["max"]) == (5000, 249999)
    assert (income["min"], income["max"]) == (15000, 149999)
    for f in (loan, income):
        assert "same currency units as the training data" in f["label"]
        assert "lakh" not in f["label"].lower()


# --- validate_inputs -------------------------------------------------------------

def test_defaults_are_valid(schema):
    assert validate_inputs(defaults(schema), schema) == []


def test_missing_and_unexpected_keys_reported(schema):
    inputs = defaults(schema)
    del inputs["CreditScore"]
    inputs["PastDefaults"] = 0
    errors = validate_inputs(inputs, schema)
    assert "CreditScore: missing" in errors
    assert "PastDefaults: not a model feature" in errors


@pytest.mark.parametrize(
    ("name", "value"),
    [("LoanAmount", 5.0), ("LoanAmount", 250_000), ("Age", 17), ("DTIRatio", 0.95)],
)
def test_out_of_range_numbers_reported(schema, name, value):
    errors = validate_inputs({**defaults(schema), name: value}, schema)
    assert len(errors) == 1 and errors[0].startswith(f"{name}:") and "training range" in errors[0]


@pytest.mark.parametrize(
    ("name", "value"),
    [("Education", "Diploma"), ("LoanTerm", 30), ("NumCreditLines", 5)],
)
def test_values_outside_options_reported(schema, name, value):
    errors = validate_inputs({**defaults(schema), name: value}, schema)
    assert len(errors) == 1 and "is not one of" in errors[0]


@pytest.mark.parametrize(
    ("name", "value"),
    [("Age", "43"), ("Age", 43.5), ("Age", True), ("DTIRatio", "0.3"),
     ("DTIRatio", float("nan")), ("Education", 1)],
)
def test_wrong_types_reported(schema, name, value):
    errors = validate_inputs({**defaults(schema), name: value}, schema)
    assert len(errors) == 1 and errors[0].startswith(f"{name}: expected")


def test_integral_float_accepted_for_int_feature(schema):
    assert validate_inputs({**defaults(schema), "Age": 43.0}, schema) == []


# --- to_model_frame --------------------------------------------------------------

def test_model_frame_has_schema_order_and_dtypes(schema):
    frame = to_model_frame({**defaults(schema), "Age": 43.0, "DTIRatio": 1 / 4}, schema)
    assert frame.shape == (1, len(schema["features"]))
    assert list(frame.columns) == feature_names(schema)
    assert {c: str(t) for c, t in frame.dtypes.items()} == {
        f["name"]: f["dtype"] for f in schema["features"]
    }
    assert frame.loc[0, "DTIRatio"] == 0.25


def test_model_frame_rejects_invalid_inputs(schema):
    with pytest.raises(ValueError, match="LoanAmount"):
        to_model_frame({**defaults(schema), "LoanAmount": 5.0}, schema)


def test_default_applicant_gets_a_probability(schema, model):
    proba = model.predict_proba(to_model_frame(defaults(schema), schema))
    assert proba.shape == (1, 2)
    assert 0.0 < proba[0, 1] < 1.0
