"""Every program in examples/python runs, in a process of its own."""

import subprocess
import sys
from pathlib import Path

import pytest

_EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "python"
_EXAMPLE_PATHS = sorted(_EXAMPLE_DIR.glob("*.py"))


def test_examples_are_found():
    assert _EXAMPLE_PATHS


@pytest.mark.parametrize("path", _EXAMPLE_PATHS, ids=lambda path: path.stem)
def test_example_runs(path, tmp_path):
    result = subprocess.run([sys.executable, str(path)], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout
