"""Assessment history: audit fields, migration of old databases, session scoping."""

import json
import sqlite3

import pytest

from credit_risk.db import COLUMNS, DISPLAY_COLUMNS, HistoryStore, migrate, table_exists
from credit_risk.predict import Assessment

ASSESSMENT = Assessment(
    pd=0.2,
    score=540,
    band="Approve – risk-based pricing",
    severity="info",
    decision="Decline – policy knock-out",
    reasons=("Loan amount is more than 5x annual income",),
    top_risk_factors=(),
    model_version="20261213-abc1234",
)
INPUTS = {"Age": 30, "Income": 20_000, "Education": "PhD"}


@pytest.fixture
def store(tmp_path):
    s = HistoryStore(tmp_path / "history.db")
    yield s
    s.close()


def columns(path, table="history"):
    with sqlite3.connect(path) as conn:
        return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def test_new_database_gets_the_full_schema(store):
    assert columns(store.path) == list(COLUMNS)
    assert store.migrations == ["created history"]


def test_row_keeps_the_audit_fields(store):
    store.add("session-a", "Jane Doe", INPUTS, ASSESSMENT)
    with sqlite3.connect(store.path) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM history").fetchone())
    assert row["session_id"] == "session-a" and row["applicant_name"] == "Jane Doe"
    assert json.loads(row["inputs_json"]) == INPUTS
    assert json.loads(row["reasons_json"]) == list(ASSESSMENT.reasons)
    assert (row["pd"], row["score"], row["band"], row["decision"], row["model_version"]) == (
        0.2,
        540,
        ASSESSMENT.band,
        ASSESSMENT.decision,
        "20261213-abc1234",
    )
    assert row["created_at"].endswith("+00:00")


def test_sessions_see_only_their_own_rows(store):
    store.add("session-a", "Alice Example", INPUTS, ASSESSMENT)
    store.add("session-b", "Bob Example", INPUTS, ASSESSMENT)
    store.add("session-b", "Bea Example", INPUTS, ASSESSMENT)
    a, b = store.for_session("session-a"), store.for_session("session-b")
    assert a["applicant_name"].tolist() == ["Alice Example"]
    assert sorted(b["applicant_name"]) == ["Bea Example", "Bob Example"]
    assert store.for_session("session-c").empty
    assert len(store.all()) == store.count() == 3
    assert list(a.columns) == DISPLAY_COLUMNS


def test_queries_are_parameterised(store):
    hostile = "x' OR '1'='1"
    store.add(hostile, "O'Brien", INPUTS, ASSESSMENT)
    store.add("session-b", "Bob", INPUTS, ASSESSMENT)
    assert store.for_session(hostile)["applicant_name"].tolist() == ["O'Brien"]
    assert store.for_session("' OR 1=1 --").empty


def make_first_version_db(path):
    """The history table of the first app version, with two rows."""
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE history (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT,
                        probability REAL, cibil INTEGER, decision TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        conn.executemany(
            "INSERT INTO history (name, probability, cibil, decision) VALUES (?, ?, ?, ?)",
            [("Old One", 0.1, 840, "Approve"), ("Old Two", 0.6, 540, "Reject")],
        )


def test_migrating_an_old_history_table_keeps_its_rows(tmp_path):
    path = tmp_path / "old.db"
    make_first_version_db(path)
    store = HistoryStore(path)
    assert set(COLUMNS) <= set(columns(path))
    assert "added history.session_id" in store.migrations
    old = store.all()
    assert sorted(old["applicant_name"]) == ["Old One", "Old Two"]
    assert old["created_at"].notna().all()
    assert store.for_session("anyone").empty  # migrated rows belong to no session
    store.add("s", "New Applicant", INPUTS, ASSESSMENT)
    assert store.count() == 3
    store.close()


def test_rows_of_the_assessments_table_are_moved(tmp_path):
    path = tmp_path / "tier.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE assessments (id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT, probability_of_default REAL, risk_score INTEGER,
                        decision TEXT, model_version TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute(
            "INSERT INTO assessments (name, probability_of_default, risk_score, "
            "decision, model_version) VALUES ('Kept Row', 0.3, 470, 'Refer', 'v1')"
        )
    store = HistoryStore(path)
    assert store.migrations == ["created history", "moved 1 rows from assessments"]
    row = store.all().iloc[0]
    assert (row["applicant_name"], row["pd"], row["score"], row["model_version"]) == (
        "Kept Row",
        0.3,
        470,
        "v1",
    )
    with sqlite3.connect(path) as conn:
        assert not table_exists(conn, "assessments")
    store.close()


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "old.db"
    make_first_version_db(path)
    HistoryStore(path).close()
    with sqlite3.connect(path) as conn:
        assert migrate(conn) == []
        assert conn.execute("SELECT COUNT(*) FROM history").fetchone()[0] == 2
