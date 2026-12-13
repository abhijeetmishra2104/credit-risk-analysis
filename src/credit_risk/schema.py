"""Load the feature schema, validate applicant inputs and build the model's input row.

The schema (artifacts/feature_schema.json) is generated from the training data
by scripts/build_feature_schema.py. Everything that needs to know the model's
inputs (the app form, validation, the frame passed to predict_proba) reads it,
so nothing matches column names by string.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "feature_schema.json"

INT_DTYPES = {"int64", "int32"}
FLOAT_DTYPES = {"float64", "float32"}


def load_schema(path: str | Path = DEFAULT_SCHEMA_PATH) -> dict:
    """Read the schema JSON and check it has the fields the app relies on."""
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    for feature in schema["features"]:
        for field in ("name", "dtype", "widget", "default", "label", "section"):
            if field not in feature:
                raise ValueError(f"schema feature {feature.get('name')!r} lacks {field!r}")
    return schema


def feature_names(schema: Mapping) -> list[str]:
    """Feature names in model column order."""
    return [f["name"] for f in schema["features"]]


def defaults(schema: Mapping) -> dict[str, Any]:
    """The default (typical) applicant: median numbers, modal categories."""
    return {f["name"]: f["default"] for f in schema["features"]}


def features_in_section(schema: Mapping, section: str) -> list[dict]:
    return [f for f in schema["features"] if f["section"] == section]


def _type_error(feature: Mapping, value: Any) -> str | None:
    """Return an error message if value has the wrong type for the feature."""
    dtype, name = feature["dtype"], feature["name"]
    if dtype in INT_DTYPES:
        is_integral = isinstance(value, Integral) or (
            isinstance(value, Real) and math.isfinite(value) and float(value).is_integer()
        )
        if isinstance(value, bool) or not is_integral:
            return f"{name}: expected a whole number, got {value!r}"
    elif dtype in FLOAT_DTYPES:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            return f"{name}: expected a number, got {value!r}"
    elif dtype == "object":
        if not isinstance(value, str):
            return f"{name}: expected text, got {value!r}"
    else:
        return f"{name}: unsupported schema dtype {dtype!r}"
    return None


def validate_inputs(inputs: Mapping[str, Any], schema: Mapping) -> list[str]:
    """List every problem with an applicant's inputs; an empty list means valid.

    Checks for missing and unexpected keys, wrong types, numbers outside the
    training range and values that are not among a select feature's options.
    """
    errors: list[str] = []
    names = feature_names(schema)

    missing = [n for n in names if n not in inputs]
    errors += [f"{n}: missing" for n in missing]
    errors += [f"{k}: not a model feature" for k in inputs if k not in names]

    for feature in schema["features"]:
        name = feature["name"]
        if name in missing:
            continue
        value = inputs[name]
        type_error = _type_error(feature, value)
        if type_error:
            errors.append(type_error)
            continue
        if "options" in feature and value not in feature["options"]:
            errors.append(f"{name}: {value!r} is not one of {feature['options']}")
        elif "min" in feature and not feature["min"] <= value <= feature["max"]:
            errors.append(
                f"{name}: {value!r} is outside the training range "
                f"{feature['min']}..{feature['max']}"
            )
    return errors


NAME_MIN_LENGTH, NAME_MAX_LENGTH = 2, 100
NAME_PUNCTUATION = " .'-"


def validate_applicant_name(name: Any) -> list[str]:
    """Problems with an applicant name; an empty list means it is acceptable.

    After trimming spaces the name must be 2-100 characters of letters (any
    alphabet), spaces and . ' - only, with at least one letter.
    """
    if not isinstance(name, str):
        return ["applicant name: expected text"]
    name = name.strip()
    errors = []
    if not NAME_MIN_LENGTH <= len(name) <= NAME_MAX_LENGTH:
        errors.append(f"applicant name: must be {NAME_MIN_LENGTH}-{NAME_MAX_LENGTH} characters")
    bad = sorted({c for c in name if not (c.isalpha() or c in NAME_PUNCTUATION)})
    if bad:
        errors.append(
            "applicant name: only letters, spaces and . ' - are allowed "
            f"(found {' '.join(repr(c) for c in bad)})"
        )
    elif name and not any(c.isalpha() for c in name):
        errors.append("applicant name: must contain a letter")
    return errors


def to_model_frame(inputs: Mapping[str, Any], schema: Mapping) -> pd.DataFrame:
    """One-row DataFrame in schema (model) column order, cast to the training dtypes.

    Raises ValueError listing every problem if the inputs are invalid, so an
    out-of-range or mistyped value never reaches the model.
    """
    errors = validate_inputs(inputs, schema)
    if errors:
        raise ValueError("invalid applicant inputs:\n- " + "\n- ".join(errors))
    names = feature_names(schema)
    frame = pd.DataFrame([[inputs[n] for n in names]], columns=names)
    return frame.astype({f["name"]: f["dtype"] for f in schema["features"]})
