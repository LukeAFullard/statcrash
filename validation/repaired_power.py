"""Is a repaired analysis sound, and does it find as much as an analysis that was sound to begin with?

    python validation/repaired_power.py [tables]

check_analysis says how small a change the block-by-block test finds 80% of the time. That change is planted in
fresh tables from the same recipe, and both that test and the repaired row-by-row analysis look for it.
"""
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np

import statcrash as sc
import whole_analysis as W

FRESH, B = 60, 199


def one(task):
    seed, kind = task
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, 79])
    r = W.recipe(kind, rng)
    r["spread"] = float(rng.choice([0.3, 0.6, 1.0]))
    col, block, tests = W.KINDS[kind]
    rough, careful = list(tests)[0], list(tests)[-1]
    rep = sc.check_analysis(tests[careful], W.make(r, rng), col, block, outcome="y", runs=600, seed=seed, workers=1)
    size = rep.results[0].detects
    if size is None:
        return None
    fair = sc.repair_analysis(tests[rough], col, block, B=B, seed=seed)
    changed, plain = [W.make(r, rng, size) for _ in range(FRESH)], [W.make(r, rng) for _ in range(FRESH)]

    def share(f, tables):
        return np.mean([f(d) <= 0.05 for d in tables])

    return (kind, share(tests[rough], plain), share(fair, plain), share(tests[careful], plain),
            share(fair, changed), share(tests[careful], changed))


if __name__ == "__main__":
    t0, count = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 24
    kinds = ("treatment by site", "trend over years", "treatment inside site")
    with mp.get_context("fork").Pool() as pool:
        R = [x for x in pool.imap_unordered(one, [(s, k) for s in range(count) for k in kinds]) if x]
    print(f"{'':22s} {'tables':>6s}   false alarms: {'rows':>5s} {'repaired':>9s} {'by block':>9s}   finds: {'repaired':>9s} {'by block':>9s}")
    for k in kinds:
        v = np.array([x[1:] for x in R if x[0] == k])
        a, b, c, d, e = v.mean(axis=0)
        print(f"{k:22s} {len(v):6d}   {'':13s} {a:5.0%} {b:9.1%} {c:9.1%}   {'':6s} {d:9.0%} {e:9.0%}")
    print(f"{time.time() - t0:.0f} s")
