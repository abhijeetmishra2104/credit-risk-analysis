"""Generate artifacts/feature_schema.json from the training data.

The schema is the single description of the model's inputs: type, training
range, a typical default, and how the app should ask for each feature. The app
builds its form from it, so the UI cannot drift from the data the model was
trained on.

Usage:
    python -m credit_risk.schema_builder [--data Loan_default.csv]
        [--out artifacts/feature_schema.json] [--exclude COL ...]
        [--meta artifacts/model_meta.json]

Columns the model does not use are left out of the schema, so the app does not
ask for them. They come from --exclude when given, otherwise from the
"dropped_features" of the model metadata (if that file exists).

Rules:
- min and max are the training min and max.
- Numeric default: the median, rounded to the step (snapped to the nearest
  option for select widgets). Categorical default: the mode.
- Numeric columns with at most MAX_SELECT_DISTINCT distinct values get a
  select widget with those values as options.
- Step is 1 for integer columns; for float columns it is the data's decimal
  precision (0.01 when every value has at most two decimals).
- Labels, units, sections and help text come from FEATURE_INFO below, because
  the dataset ships without a data dictionary. Money columns carry no currency:
  the dataset does not state one.

Running the script twice on unchanged data leaves the file byte-identical:
generated_at is only refreshed when some other field changes.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from credit_risk.data import ROOT, sha256_of

DEFAULT_DATA = ROOT / "Loan_default.csv"
DEFAULT_OUT = ROOT / "artifacts" / "feature_schema.json"
DEFAULT_META = ROOT / "artifacts" / "model_meta.json"

TARGET = "Default"
ID_COLUMNS = ("LoanID",)
MAX_SELECT_DISTINCT = 10
MAX_DECIMALS = 6
MONEY = "same currency units as the training data"

SECTIONS = ("personal", "loan", "credit")

# label, unit, section, help. Units are metadata; labels are what the form shows.
FEATURE_INFO: dict[str, dict[str, str | None]] = {
    "Age": {
        "label": "Age (years)",
        "unit": "years",
        "section": "personal",
        "help": "Applicant's age in whole years.",
    },
    "Education": {
        "label": "Education",
        "unit": None,
        "section": "personal",
        "help": "Highest completed level of education.",
    },
    "MaritalStatus": {
        "label": "Marital status",
        "unit": None,
        "section": "personal",
        "help": "Applicant's marital status.",
    },
    "HasDependents": {
        "label": "Has dependents",
        "unit": None,
        "section": "personal",
        "help": "Whether anyone depends on the applicant financially.",
    },
    "LoanAmount": {
        "label": f"Loan amount ({MONEY})",
        "unit": "currency units",
        "section": "loan",
        "help": "Amount requested, in the same plain currency units as the training data "
        "(not thousands or lakhs).",
    },
    "LoanTerm": {
        "label": "Loan term (months)",
        "unit": "months",
        "section": "loan",
        "help": "Repayment period in months.",
    },
    "InterestRate": {
        "label": "Interest rate (% per year)",
        "unit": "% per year",
        "section": "loan",
        "help": "Annual interest rate as a percentage, e.g. 12.5 for 12.5%.",
    },
    "LoanPurpose": {
        "label": "Loan purpose",
        "unit": None,
        "section": "loan",
        "help": "What the loan is for.",
    },
    "HasCoSigner": {
        "label": "Has a co-signer",
        "unit": None,
        "section": "loan",
        "help": "Whether another person co-signs the loan.",
    },
    "Income": {
        "label": f"Annual income ({MONEY})",
        "unit": "currency units per year",
        "section": "credit",
        "help": "Gross yearly income, in the same plain currency units as the training data "
        "(not thousands or lakhs).",
    },
    "CreditScore": {
        "label": "Credit score",
        "unit": "points",
        "section": "credit",
        "help": "Bureau-style credit score; higher is better.",
    },
    "MonthsEmployed": {
        "label": "Months employed",
        "unit": "months",
        "section": "credit",
        "help": "Months in current employment.",
    },
    "NumCreditLines": {
        "label": "Number of credit lines",
        "unit": "count",
        "section": "credit",
        "help": "Open credit lines (cards, loans) in the applicant's name.",
    },
    "DTIRatio": {
        "label": "Debt-to-income ratio (fraction, 0.35 = 35%)",
        "unit": "fraction (0.35 = 35%)",
        "section": "credit",
        "help": "Monthly debt payments divided by monthly income, as a fraction between 0 and 1.",
    },
    "EmploymentType": {
        "label": "Employment type",
        "unit": None,
        "section": "credit",
        "help": "Applicant's current employment type.",
    },
    "HasMortgage": {
        "label": "Has a mortgage",
        "unit": None,
        "section": "credit",
        "help": "Whether the applicant already has a mortgage.",
    },
}


def decimals_needed(values: pd.Series) -> int:
    """Smallest number of decimals that represents every value exactly."""
    for d in range(MAX_DECIMALS + 1):
        if ((values - values.round(d)).abs() < 1e-9).all():
            return d
    return MAX_DECIMALS


def numeric_spec(col: pd.Series) -> dict:
    is_int = pd.api.types.is_integer_dtype(col)
    if is_int:
        step, decimals = 1, 0
    else:
        decimals = decimals_needed(col)
        step = round(10.0**-decimals, decimals)

    def cast(x):
        return int(x) if is_int else round(float(x), decimals)

    median = col.median()
    spec: dict = {"min": cast(col.min()), "max": cast(col.max()), "step": cast(step)}
    if not is_int:
        spec["format"] = f"%.{decimals}f"

    distinct = sorted(col.unique())
    if len(distinct) <= MAX_SELECT_DISTINCT:
        options = [cast(v) for v in distinct]
        spec = {"widget": "select", "options": options, **spec}
        spec["default"] = min(options, key=lambda o: (abs(o - median), o))
    else:
        spec = {"widget": "number", **spec}
        spec["default"] = cast(round(median / step) * step)
    return spec


def categorical_spec(col: pd.Series) -> dict:
    options = sorted(str(v) for v in col.dropna().unique())
    mode = sorted(str(v) for v in col.mode())[0]
    return {"widget": "select", "options": options, "default": mode}


def schema_dtype(col: pd.Series) -> str:
    """The dtype recorded in the schema: text columns are "object" under any pandas.

    pandas 3 stores text as the new "str" dtype where pandas 2 used object, so
    the raw dtype name would make the committed schema depend on the pandas version.
    """
    return str(col.dtype) if pd.api.types.is_numeric_dtype(col) else "object"


def excluded_from_meta(meta_path: Path = DEFAULT_META) -> list[str]:
    """Feature columns the model metadata lists as dropped ([] without metadata)."""
    if not meta_path.exists():
        return []
    dropped = json.loads(meta_path.read_text(encoding="utf-8")).get("dropped_features", {})
    return sorted(c for c in dropped if c not in ID_COLUMNS)


def build_schema(df: pd.DataFrame, source: Path, exclude: list[str] | tuple = ()) -> dict:
    unknown_excluded = set(exclude) - set(df.columns)
    if unknown_excluded:
        raise KeyError(f"cannot exclude columns missing from the data: {sorted(unknown_excluded)}")
    features = []
    skip = [TARGET, *[c for c in ID_COLUMNS if c in df.columns], *exclude]
    for name in df.columns.drop(skip):
        if name not in FEATURE_INFO:
            raise KeyError(f"No label/unit/section for column {name!r}: add it to FEATURE_INFO")
        info = FEATURE_INFO[name]
        col = df[name]
        dtype = schema_dtype(col)
        spec = categorical_spec(col) if dtype == "object" else numeric_spec(col)
        entry = {
            "name": name,
            "dtype": dtype,
            **spec,
            "label": info["label"],
            "unit": info["unit"],
            "section": info["section"],
            "help": info["help"],
        }
        features.append(entry)

    unknown = set(FEATURE_INFO) - {f["name"] for f in features} - set(exclude)
    if unknown:
        raise KeyError(f"FEATURE_INFO lists columns missing from the data: {sorted(unknown)}")

    schema = {
        "generated_at": None,
        "source": source.name,
        "source_sha256": sha256_of(source),
        "n_rows": int(len(df)),
        "target": TARGET,
        "sections": list(SECTIONS),
        "features": features,
    }
    if exclude:
        schema["excluded_features"] = sorted(exclude)
    return schema


def write_schema(schema: dict, out: Path) -> bool:
    """Write the schema; keep the old generated_at if nothing else changed.

    Returns True when the file content changed.
    """
    previous = None
    if out.exists():
        previous = json.loads(out.read_text(encoding="utf-8"))
        if {**previous, "generated_at": None} == schema:
            schema = {**schema, "generated_at": previous["generated_at"]}
    if schema["generated_at"] is None:
        schema = {**schema, "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}

    text = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    changed = not out.exists() or out.read_text(encoding="utf-8") != text
    if changed:
        out.write_text(text, encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="columns to leave out (default: dropped_features of --meta)",
    )
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    args = parser.parse_args(argv)

    exclude = args.exclude if args.exclude is not None else excluded_from_meta(args.meta)
    df = pd.read_csv(args.data)
    schema = build_schema(df, args.data, exclude)
    changed = write_schema(schema, args.out)
    status = "written" if changed else "unchanged"
    print(f"{args.out} {status}: {len(schema['features'])} features from {schema['n_rows']} rows")


if __name__ == "__main__":
    main()
