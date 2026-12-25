"""The R side, r/statcrash.R. Skipped when R or its package reticulate is not installed."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def r(*args, **kw):
    env = {**os.environ, "RETICULATE_PYTHON": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(["Rscript", *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, **kw)


@pytest.mark.skipif(
    not shutil.which("Rscript")
    or r("-e", 'if (!requireNamespace("reticulate", quietly = TRUE) || packageVersion("reticulate") < "1.36") quit(status = 1)').returncode,
    reason="needs R with a recent reticulate",
)
def test_r():
    pytest.importorskip("pandas")
    done = r("r/test_statcrash.R")
    assert "all checks of the R side passed" in done.stdout, done.stdout[-3000:] + done.stderr[-3000:]
