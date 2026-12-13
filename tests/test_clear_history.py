"""scripts/clear_history.py: guarded deletion of the assessment history."""

import importlib.util
import sqlite3
import subprocess
import sys

import pytest

from conftest import ROOT
from credit_risk.db import HistoryStore
from credit_risk.predict import Assessment

SCRIPT = ROOT / "scripts" / "clear_history.py"
ASSESSMENT = Assessment(
    pd=0.1,
    score=650,
    band="b",
    severity="success",
    decision="b",
    reasons=(),
    top_risk_factors=(),
    model_version="v",
)


def _load_script():
    spec = importlib.util.spec_from_file_location("clear_history", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


clear_history = _load_script()


class Result:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout = returncode, stdout


@pytest.fixture
def run(capsys):
    """Run the script's main() in-process and capture what it prints."""

    def _run(*args):
        code = clear_history.main([str(a) for a in args])
        return Result(code, capsys.readouterr().out)

    return _run


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "history.db"
    store = HistoryStore(path)
    for session in ("a", "b", "b"):
        store.add(session, "Jane", {"Age": 30}, ASSESSMENT)
    store.close()
    return path


def rows(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]


def test_without_yes_nothing_is_deleted(run, db):
    out = run("--db", db)
    assert out.returncode == 1
    assert "3 rows would be deleted" in out.stdout and "--yes" in out.stdout
    assert rows(db) == 3


def test_with_yes_every_row_is_deleted(run, db):
    out = run("--db", db, "--yes")
    assert out.returncode == 0, out.stderr
    assert "deleted 3 rows" in out.stdout
    assert rows(db) == 0


def test_command_line_reads_the_database_path_from_the_environment(db):
    env = {"PATH": "/usr/bin:/bin", "CREDIT_DB_PATH": str(db)}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--yes"], capture_output=True, text=True, env=env, cwd=ROOT
    )
    assert out.returncode == 0, out.stderr
    assert f"{db.resolve()}: deleted 3 rows" in out.stdout


def test_missing_database_is_not_created(run, tmp_path):
    path = tmp_path / "absent.db"
    out = run("--db", path, "--yes")
    assert out.returncode == 0 and "no database" in out.stdout
    assert not path.exists()


def test_missing_table_is_reported(run, tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    out = run("--db", path, "--yes")
    assert out.returncode == 0 and "no history table" in out.stdout


def test_unmigrated_assessments_table_is_cleared(run, tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE assessments (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO assessments (name) VALUES ('x')")
    assert "1 rows would be deleted (assessments: 1)" in run("--db", path).stdout
    assert run("--db", path, "--yes").returncode == 0
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0] == 0
