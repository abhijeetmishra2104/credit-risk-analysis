"""Runtime settings from environment variables."""

from pathlib import Path

from credit_risk.config import ROOT, Settings, get_settings


def test_defaults_are_absolute_repo_paths():
    s = Settings.from_env({})
    assert s.artifacts_dir == ROOT / "artifacts"
    assert s.db_path == ROOT / "credit_history.db"
    assert s.logo_path.is_absolute() and s.logo_path.exists()
    assert s.show_all_history is False


def test_environment_overrides(tmp_path):
    s = Settings.from_env(
        {
            "CREDIT_DB_PATH": str(tmp_path / "h.db"),
            "CREDIT_ARTIFACTS_DIR": "relative/dir",
            "SHOW_ALL_HISTORY": "True",
        }
    )
    assert s.db_path == tmp_path / "h.db"
    assert s.artifacts_dir == Path("relative/dir").resolve()
    assert s.show_all_history is True


def test_flag_accepts_only_true_values():
    for value, expected in [
        ("1", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("0", False),
        ("", False),
    ]:
        assert Settings.from_env({"SHOW_ALL_HISTORY": value}).show_all_history is expected


def test_get_settings_reads_the_process_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CREDIT_DB_PATH", str(tmp_path / "x.db"))
    assert get_settings().db_path == tmp_path / "x.db"
