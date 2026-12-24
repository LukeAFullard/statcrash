"""How often is a sound analysis accused? 240 tables whose blocks do not differ, so analysing row by row is right.

    python validation/sound_accused.py
"""

import multiprocessing as mp
import warnings

import numpy as np
import whole_analysis as w

import statcrash as sc


def one(task):
    seed, kind = task
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, 771])
    r = w.recipe(kind, rng)
    r["spread"] = 0.0
    col, block, tests = w.KINDS[kind]
    name = next(iter(tests))
    d = w.make(r, rng, float(rng.choice([0, 1.0])))
    kw = dict(outcome="y", runs=200, seed=seed, workers=1, sensitivity=False)
    return sc.check_analysis({name: tests[name]}, d, col, block, **kw).results[0].status


if __name__ == "__main__":
    with mp.get_context("fork").Pool() as pool:
        got = pool.map(one, [(s, k) for s in range(120) for k in ("treatment by site", "trend over years")], chunksize=2)
    print(f"{len(got)} sound analyses: " + ", ".join(f"{got.count(s)} {s}" for s in ("sound", "unclear", "false alarms")))
