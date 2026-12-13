"""Delete the stored assessment history, after saying how much will go.

Usage:
    python scripts/clear_history.py [--db PATH]          # dry run: report the row count
    python scripts/clear_history.py [--db PATH] --yes    # delete every row

The database path defaults to the app's setting (CREDIT_DB_PATH, see
credit_risk.config). A missing database or table is reported, never created.
Exit status: 0 when rows were deleted or there was nothing to delete, 1 on a
dry run that found rows.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from credit_risk.config import get_settings
from credit_risk.db import LEGACY_TABLE, TABLE, table_exists

TABLES = (TABLE, LEGACY_TABLE)  # LEGACY_TABLE: databases the app has not migrated yet


def count_rows(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in TABLES
        if table_exists(conn, t)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Delete the assessment history.")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite file (default: CREDIT_DB_PATH or <repo>/credit_history.db)",
    )
    parser.add_argument("--yes", action="store_true", help="really delete the rows")
    args = parser.parse_args(argv)
    path = (args.db or get_settings().db_path).resolve()

    if not path.exists():
        print(f"{path}: no database, nothing to delete")
        return 0
    conn = sqlite3.connect(f"file:{path}?mode={'rw' if args.yes else 'ro'}", uri=True)
    try:
        counts = count_rows(conn)
        total = sum(counts.values())
        if not counts:
            print(f"{path}: no history table, nothing to delete")
            return 0
        detail = ", ".join(f"{t}: {n}" for t, n in counts.items())
        if not args.yes:
            print(
                f"{path}: {total} rows would be deleted ({detail}). "
                "Run again with --yes to delete them."
            )
            return 1 if total else 0
        with conn:
            for table in counts:
                conn.execute(f"DELETE FROM {table}")
        print(f"{path}: deleted {total} rows ({detail})")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
