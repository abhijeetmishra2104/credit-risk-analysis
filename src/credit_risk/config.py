"""Runtime settings, read from environment variables with safe defaults.

| Variable              | Default                        | Meaning                              |
|-----------------------|--------------------------------|--------------------------------------|
| CREDIT_ARTIFACTS_DIR  | <repo>/artifacts               | model, metadata and feature schema   |
| CREDIT_DB_PATH        | <repo>/credit_history.db       | SQLite assessment history            |
| SHOW_ALL_HISTORY      | false                          | show every session's history (admin) |

Paths are absolute, so the app, API and scripts work from any directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGO_PATH = ROOT / "bank_logo.png"
TRUE_VALUES = {"1", "true", "yes", "on"}


def _flag(value: str | None) -> bool:
    return (value or "").strip().lower() in TRUE_VALUES


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = ROOT / "artifacts"
    db_path: Path = ROOT / "credit_history.db"
    logo_path: Path = LOGO_PATH
    show_all_history: bool = False

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        default = cls()
        return cls(
            artifacts_dir=Path(env.get("CREDIT_ARTIFACTS_DIR", default.artifacts_dir)).resolve(),
            db_path=Path(env.get("CREDIT_DB_PATH", default.db_path)).resolve(),
            logo_path=default.logo_path,
            show_all_history=_flag(env.get("SHOW_ALL_HISTORY")),
        )


def get_settings() -> Settings:
    return Settings.from_env()
