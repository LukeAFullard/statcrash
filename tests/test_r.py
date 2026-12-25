"""The R package in r/. Its own checks are skipped when R or its package reticulate is not installed."""
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import statcrash as sc

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "r").exists(), reason="the R package is not part of this download")


def test_the_r_package_carries_the_same_python_code():
    copies = runpy.run_path(str(ROOT / "r/update.py"))["COPIES"]
    assert len(copies) > 10
    for source, copy in copies.items():
        assert copy.exists() and copy.read_text(encoding="utf-8") == source.read_text(encoding="utf-8"), "run: python r/update.py"
    assert {p.name for p in (ROOT / "r/inst/python/statcrash").glob("*.py")} == {p.name for p in copies if p.suffix == ".py"}


def test_versions_agree():
    r = re.search(r"^Version: (.+)$", (ROOT / "r/DESCRIPTION").read_text(encoding="utf-8"), re.M)[1]
    python = re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]
    assert r == python == sc.__version__


def run(*args, **more):
    return subprocess.run(args, cwd=ROOT, env={**os.environ, **more}, capture_output=True, text=True, timeout=600)


@pytest.mark.skipif(
    not shutil.which("Rscript")
    or run("Rscript", "-e", 'if (!requireNamespace("reticulate", quietly = TRUE) || packageVersion("reticulate") < "1.41") quit(status = 1)').returncode,
    reason="needs R with reticulate 1.41 or later",
)
def test_r(tmp_path):
    pytest.importorskip("pandas")
    done = run("R", "CMD", "INSTALL", "--no-docs", f"--library={tmp_path}", "r")
    assert not done.returncode, done.stderr[-3000:]
    libs = os.pathsep.join([str(tmp_path), os.environ.get("R_LIBS", "")])
    done = run("Rscript", "r/tests/checks.R", R_LIBS=libs, RETICULATE_PYTHON=sys.executable)
    assert "all checks of the R side passed" in done.stdout, done.stdout[-3000:] + done.stderr[-3000:]
