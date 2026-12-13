"""Data loading and the stratified train/valid/test split."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.data import (
    CATEGORICAL,
    COLUMNS,
    ID_COLUMN,
    NUMERIC,
    TARGET,
    load_data,
    split_data,
    xy,
)


@pytest.fixture(scope="module")
def frame():
    """A synthetic frame shaped like Loan_default.csv with a 12% default rate."""
    rng = np.random.default_rng(0)
    n = 10_000
    df = pd.DataFrame({c: rng.integers(0, 100, n) for c in NUMERIC})
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b"], n)
    df[ID_COLUMN] = [f"id{i}" for i in range(n)]
    df[TARGET] = (rng.random(n) < 0.12).astype(int)
    return df[COLUMNS]


def test_split_sizes_are_60_20_20(frame):
    s = split_data(frame)
    assert [len(p) for p in s] == [6000, 2000, 2000]


def test_splits_are_disjoint_and_complete(frame):
    s = split_data(frame)
    ids = [set(p[ID_COLUMN]) for p in s]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert set().union(*ids) == set(frame[ID_COLUMN])


def test_splits_are_stratified(frame):
    overall = frame[TARGET].mean()
    for part in split_data(frame):
        assert part[TARGET].mean() == pytest.approx(overall, abs=0.002)


def test_split_is_deterministic(frame):
    a, b = split_data(frame), split_data(frame)
    for pa, pb in zip(a, b):
        assert pa.index.equals(pb.index)
    assert not split_data(frame, seed=1).train.index.equals(a.train.index)


def test_xy_keeps_feature_order(frame):
    X, y = xy(frame, ["Income", "Age"])
    assert list(X.columns) == ["Income", "Age"]
    assert y.name == TARGET


def test_load_data_rejects_unexpected_columns(frame, tmp_path):
    path = tmp_path / "bad.csv"
    frame.drop(columns=["Age"]).assign(Extra=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing=\\['Age'\\] extra=\\['Extra'\\]"):
        load_data(path)


def test_load_data_reads_valid_file(frame, tmp_path):
    path = tmp_path / "ok.csv"
    frame.to_csv(path, index=False)
    assert load_data(path).shape == frame.shape


def test_split_fractions_can_be_passed_in(frame):
    splits = split_data(frame, fractions={"train": 0.5, "valid": 0.25, "test": 0.25})
    assert [len(s) for s in splits] == pytest.approx([len(frame) * f for f in (0.5, 0.25, 0.25)],
                                                     abs=1)


def test_split_fractions_must_sum_to_one(frame):
    with pytest.raises(ValueError, match="sum to 1"):
        split_data(frame, fractions={"train": 0.6, "valid": 0.3, "test": 0.2})
