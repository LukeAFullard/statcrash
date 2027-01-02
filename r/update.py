"""Copies the Python code into the R package, so that installing the R package is enough. Run it after every change in src/.

    python r/update.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPIES = {
    **{p: ROOT / "r/inst/python/statcrash" / p.name for p in sorted((ROOT / "src/statcrash").glob("*.py"))},
    **{ROOT / "examples" / f: ROOT / "r/inst/extdata" / f for f in ("classes.csv", "nz_road_deaths.csv", "sea_ice.csv", "state_income.csv")},
}

if __name__ == "__main__":
    shutil.rmtree(ROOT / "r/inst", ignore_errors=True)
    for source, copy in COPIES.items():
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, copy)
    print(f"copied {len(COPIES)} files")
