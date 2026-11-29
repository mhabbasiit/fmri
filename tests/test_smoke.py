"""Smoke tests: no imaging data and no external neuroimaging tools needed."""

import py_compile
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PY_FILES = sorted(p for p in REPO.glob("*.py"))
SH_FILES = sorted(p for p in REPO.glob("*.sh"))
ENTRY_POINTS = [
    "pipeline_runner.py",
    "run_connectivity.py",
    "connectivity_matrix.py",
    "parcellation_helper_special.py",
    "fmri_qc.py",
    "subject_manager.py",
]


@pytest.mark.parametrize("path", PY_FILES, ids=lambda p: p.name)
def test_python_syntax(path):
    py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize("path", SH_FILES, ids=lambda p: p.name)
def test_shell_syntax(path):
    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", ENTRY_POINTS)
def test_help(script):
    result = subprocess.run([sys.executable, script, "--help"], cwd=REPO,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()


def test_launcher_help():
    result = subprocess.run(["bash", "launcher.sh", "--help"], cwd=REPO,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Usage:" in result.stdout
