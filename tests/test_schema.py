"""Feature schema: generated from the training data and used to build the app form."""

import joblib
import pytest

from conftest import APP_PATH, ROOT, SCHEMA_PATH
from credit_risk import schema_builder as builder
from credit_risk.schema import (
    defaults,
    feature_names,
    load_schema,
    to_model_frame,
    validate_applicant_name,
    validate_inputs,
)


@pytest.fixture(scope="module")
def schema():
    return load_schema(SCHEMA_PATH)


@pytest.fixture(scope="module")
def model():
    return joblib.load(ROOT / "artifacts" / "model.joblib")


def _feature(schema, name):
    return next(f for f in schema["features"] if f["name"] == name)


# --- Schema agrees with the model and the data ---------------------------------


def test_schema_matches_model(schema, model):
    assert feature_names(schema) == list(model.feature_names_in_)


def test_schema_matches_model_metadata(schema):
    import json

    meta = json.loads((ROOT / "artifacts" / "model_meta.json").read_text(encoding="utf-8"))
    assert feature_names(schema) == meta["features"]
    assert schema["excluded_features"] == sorted(
        f for f in meta["dropped_features"] if f != "LoanID"
    )


def test_schema_dtypes_match_training_data(schema, training_df):
    used = training_df[feature_names(schema)]
    import pandas as pd

    # Text columns are recorded as "object" whether pandas stores them as object
    # (pandas 2) or as its "str" dtype (pandas 3).
    assert {f["name"]: f["dtype"] for f in schema["features"]} == {
        c: str(t) if pd.api.types.is_numeric_dtype(t) else "object" for c, t in used.dtypes.items()
    }


def test_schema_file_is_up_to_date_with_training_data(schema, training_df):
    """Regenerating from the CSV gives the committed schema (apart from its timestamp)."""
    fresh = builder.build_schema(
        training_df, ROOT / "Loan_default.csv", builder.excluded_from_meta()
    )
    assert fresh == {**schema, "generated_at": None}


@pytest.fixture(scope="module")
def small_df():
    """Twenty training rows: enough to build a schema quickly."""
    import pandas as pd

    return pd.read_csv(ROOT / "Loan_default.csv", nrows=20).drop(columns=["LoanID"])


def test_excluded_features_are_left_out_and_recorded(small_df):
    out = builder.build_schema(
        small_df, ROOT / "Loan_default.csv", exclude=["InterestRate", "MaritalStatus"]
    )
    names = [f["name"] for f in out["features"]]
    assert "InterestRate" not in names and "MaritalStatus" not in names
    assert len(names) == small_df.shape[1] - 1 - 2  # minus target and the two excluded
    assert out["excluded_features"] == ["InterestRate", "MaritalStatus"]


def test_no_exclusion_adds_no_key(small_df):
    out = builder.build_schema(small_df, ROOT / "Loan_default.csv")
    assert "excluded_features" not in out


def test_string_dtype_text_columns_build_the_same_schema(small_df):
    """pandas 3 reads text as a string dtype, not object; the schema must not change."""
    text = small_df.select_dtypes(exclude="number").columns
    as_strings = small_df.astype({c: "string" for c in text})
    assert len(text) > 0
    assert builder.build_schema(as_strings, ROOT / "Loan_default.csv") == builder.build_schema(
        small_df, ROOT / "Loan_default.csv"
    )


def test_excluding_an_unknown_column_fails(small_df):
    with pytest.raises(KeyError, match="NotAColumn"):
        builder.build_schema(small_df, ROOT / "Loan_default.csv", exclude=["NotAColumn"])


def test_exclusions_read_from_model_metadata(tmp_path):
    import json

    meta = tmp_path / "model_meta.json"
    meta.write_text(
        json.dumps(
            {"dropped_features": {"LoanID": "id", "HasDependents": "x", "InterestRate": "y"}}
        )
    )
    assert builder.excluded_from_meta(meta) == ["HasDependents", "InterestRate"]
    assert builder.excluded_from_meta(tmp_path / "missing.json") == []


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
    for name in ("DTIRatio",):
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
    [
        ("Age", "43"),
        ("Age", 43.5),
        ("Age", True),
        ("DTIRatio", "0.3"),
        ("DTIRatio", float("nan")),
        ("Education", 1),
    ],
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


# --- App defaults (end-to-end) ----------------------------------------------


def _feature_for_widget(widget, features):
    """Map a Streamlit widget to its feature: by key 'feat_<name>', else by label."""
    key = getattr(widget, "key", None) or ""
    if key.startswith("feat_"):
        return key.removeprefix("feat_")
    label = "".join(ch for ch in widget.label.lower() if ch.isalnum())
    matches = [f for f in features if f.lower() in label]
    return max(matches, key=len) if matches else None


def test_app_defaults_inside_training_range(training_ranges, tmp_path, monkeypatch):
    """Every numeric input must start inside the range the model was trained on."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(APP_PATH)).run(timeout=120)
    assert not at.exception, at.exception

    seen, out_of_range = set(), []
    for widget in list(at.number_input) + list(at.selectbox):
        feature = _feature_for_widget(widget, training_ranges)
        if feature not in training_ranges:
            continue  # categorical selectbox or a non-feature input
        seen.add(feature)
        lo, hi = training_ranges[feature]
        if not lo <= widget.value <= hi:
            out_of_range.append(f"{feature}={widget.value!r} (train {lo}..{hi})")

    assert not out_of_range, "defaults outside training range: " + ", ".join(out_of_range)
    expected = set(training_ranges) & set(feature_names(load_schema(SCHEMA_PATH)))
    assert seen == expected, f"numeric features without a widget: {expected - seen}"


# --- Applicant name --------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["Jo", "Jane O'Brien-Smith", "  Dr. Ada Lovelace  ", "José Núñez", "李小龙", "A" * 100]
)
def test_valid_applicant_names(name):
    assert validate_applicant_name(name) == []


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("", "2-100 characters"),
        ("   ", "2-100 characters"),
        ("J", "2-100 characters"),
        ("A" * 101, "2-100 characters"),
        ("../evil", "only letters"),
        ("<b>x", "only letters"),
        ("Robert'); DROP TABLE history;--", "only letters"),
        ("Agent 007", "only letters"),
        ("--", "must contain a letter"),
        (None, "expected text"),
    ],
)
def test_invalid_applicant_names(name, fragment):
    errors = validate_applicant_name(name)
    assert errors and any(fragment in e for e in errors), errors


def test_builder_cli_writes_then_keeps_the_schema(small_df, tmp_path, capsys):
    data, out = tmp_path / "loans.csv", tmp_path / "schema.json"
    small_df.assign(LoanID="x").to_csv(data, index=False)
    builder.main(["--data", str(data), "--out", str(out), "--exclude", "InterestRate"])
    assert "written" in capsys.readouterr().out
    first = out.read_text(encoding="utf-8")
    builder.main(["--data", str(data), "--out", str(out), "--exclude", "InterestRate"])
    assert "unchanged" in capsys.readouterr().out
    assert out.read_text(encoding="utf-8") == first  # generated_at kept: byte-identical


def test_builder_rejects_columns_without_labels(small_df):
    with pytest.raises(KeyError, match="FEATURE_INFO"):
        builder.build_schema(small_df.assign(Mystery=1), ROOT / "Loan_default.csv")
