"""requirements.txt must be plain UTF-8 with exact pins, so every tool can read it."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[0-9][^\s]*$")


def _raw() -> bytes:
    return (ROOT / "requirements.txt").read_bytes()


def test_requirements_is_utf8_without_bom_or_crlf():
    raw = _raw()
    raw.decode("utf-8")  # raises UnicodeDecodeError if not UTF-8
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM present"
    assert not raw.startswith((b"\xff\xfe", b"\xfe\xff")), "UTF-16 BOM present"
    assert b"\r" not in raw, "CR line endings present"


def test_every_requirement_is_an_exact_pin():
    bad = []
    for line in _raw().decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line == "-e .":
            continue
        if not PIN.match(line):
            bad.append(line)
    assert not bad, f"lines that are not exact pins: {bad}"


def test_local_package_is_installed_last():
    lines = [ln.strip() for ln in _raw().decode("utf-8").splitlines() if ln.strip()]
    assert lines[-1] == "-e ."
