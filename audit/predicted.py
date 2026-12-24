"""What statcrash's made-up everyday data say about the tests in real_data.py, to compare with the real records.

The mean false-alarm rate over 2000 random mixtures of group sizes (8 to 200), shape, rounding and nondetects.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from real_data import TESTS

import statcrash as sc
from statcrash.api import _overall
from statcrash.engine import Runner
from statcrash.hunt import mixture


def job(name):
    d = sc.DESIGNS["two-sample"]
    axes = d.active_axes()
    with Runner(TESTS[name], d, seed=5, workers=1) as run:
        o = _overall(run, mixture(np.random.default_rng(6), axes, d.plain(axes), 2000), 10)
    return name, o.rates[0], o.interval


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if sys.argv[1:] else 2) as ex:
        out = {n: {"rate": r, "ci99": ci} for n, r, ci in ex.map(job, TESTS)}
    Path(__file__).with_name("predicted.json").write_text(json.dumps(out, indent=1))
    for n, v in out.items():
        print(f"{n:24s} {v['rate']:.1%}  ({v['ci99'][0]:.1%} to {v['ci99'][1]:.1%})")
