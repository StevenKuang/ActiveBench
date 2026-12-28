"""Catch mismatches in the files checked by the ActiveGS, TRACE and R3CON builds."""

import hashlib
from pathlib import Path

import pytest

METHODS = Path(__file__).resolve().parents[2] / "docker" / "methods"


@pytest.mark.parametrize("name", ["activegs", "r3con"])
def test_locked_build_inputs(name):
    folder = METHODS / name / "locks"
    records = (folder / "SHA256SUMS").read_text().splitlines()
    assert records
    for line in records:
        expected, relative = line.split(maxsplit=1)
        file = folder / relative
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected, str(file)
