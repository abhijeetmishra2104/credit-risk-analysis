"""Assessment history in SQLite: an audit trail scoped to the browser session.

Each row keeps what a model-risk or adverse-action review needs: the inputs,
the PD, score, band, decision, knock-out reasons and the model version. The
app shows a session only its own rows; all rows are shown only when the
SHOW_ALL_HISTORY setting is on.

``migrate`` brings older databases up to date without losing rows:
- a ``history`` table from the first version of the app (name, probability,
  cibil, decision, timestamp) gets the missing columns added in place;
- rows of the ``assessments`` table used after it are copied into ``history``
  and that table is dropped, in one transaction.
Migrated rows have no session, so only the all-history view shows them.

Every query is parameterised.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:  # importing predict loads the model stack; scripts need only the DB
    from credit_risk.predict import Assessment

TABLE = "history"
LEGACY_TABLE = "assessments"
COLUMNS = {  # name -> type, in table order
    "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
    "session_id": "TEXT",
    "applicant_name": "TEXT",
    "inputs_json": "TEXT",
    "pd": "REAL",
    "score": "INTEGER",
    "band": "TEXT",
    "decision": "TEXT",
    "reasons_json": "TEXT",
    "model_version": "TEXT",
    "created_at": "TEXT",
}
DISPLAY_COLUMNS = [
    "created_at",
    "applicant_name",
    "pd",
    "score",
    "band",
    "decision",
    "model_version",
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        is not None
    )


def migrate(conn: sqlite3.Connection) -> list[str]:
    """Create or upgrade the history table; returns a description of each change."""
    changes = []
    with conn:  # one transaction: all of it or none of it
        conn.execute("BEGIN")
        if not table_exists(conn, TABLE):
            cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
            conn.execute(f"CREATE TABLE {TABLE} ({cols})")
            changes.append(f"created {TABLE}")
        existing = set(_table_columns(conn, TABLE))
        for name, kind in COLUMNS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {TABLE} ADD COLUMN {name} {kind}")
                changes.append(f"added {TABLE}.{name}")
        legacy = set(_table_columns(conn, TABLE))
        if {"name", "timestamp"} <= legacy:  # first app version: keep names and times readable
            conn.execute(f"UPDATE {TABLE} SET applicant_name = name WHERE applicant_name IS NULL")
            conn.execute(f"UPDATE {TABLE} SET created_at = timestamp WHERE created_at IS NULL")
        if table_exists(conn, LEGACY_TABLE):
            moved = conn.execute(
                f"INSERT INTO {TABLE} (applicant_name, pd, score, decision, model_version, "
                "created_at) SELECT name, probability_of_default, risk_score, decision, "
                f"model_version, timestamp FROM {LEGACY_TABLE}"
            ).rowcount
            conn.execute(f"DROP TABLE {LEGACY_TABLE}")
            changes.append(f"moved {moved} rows from {LEGACY_TABLE}")
    return changes


class HistoryStore:
    """One SQLite connection shared by every session of the process (Streamlit's
    cache_resource); a lock serialises its use across threads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self.migrations = migrate(self._conn)

    def add(
        self,
        session_id: str,
        applicant_name: str,
        inputs: Mapping[str, Any],
        assessment: Assessment,
    ) -> int:
        row = {
            "session_id": session_id,
            "applicant_name": applicant_name,
            "inputs_json": json.dumps(dict(inputs), sort_keys=True, default=str),
            "pd": assessment.pd,
            "score": assessment.score,
            "band": assessment.band,
            "decision": assessment.decision,
            "reasons_json": json.dumps(list(assessment.reasons)),
            "model_version": assessment.model_version,
            "created_at": _now(),
        }
        names = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"INSERT INTO {TABLE} ({names}) VALUES ({marks})", tuple(row.values())
            )
        return int(cur.lastrowid)

    def _frame(self, where: str = "", params: tuple = ()) -> pd.DataFrame:
        query = (
            f"SELECT {', '.join(DISPLAY_COLUMNS)} FROM {TABLE} {where} "
            "ORDER BY created_at DESC, id DESC"
        )
        with self._lock:
            return pd.read_sql_query(query, self._conn, params=params)

    def for_session(self, session_id: str) -> pd.DataFrame:
        """This session's assessments, newest first."""
        return self._frame("WHERE session_id = ?", (session_id,))

    def all(self) -> pd.DataFrame:
        """Every assessment, migrated rows included (admin view)."""
        return self._frame()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
