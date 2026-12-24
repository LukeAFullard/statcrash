"""Mann-Kendall variants on series with memory but no trend: how often does each one report a trend?

Monthly series, first-order autoregressive, normal. Every method sees the same series. The last column is the share
of real trends found (a rise of 1 SD over the record, no memory), which shows what the protection costs.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
import MannKS as mk
import numpy as np
import pandas as pd
import pymannkendall as pmk

import statcrash as sc
from statcrash.engine import quiet

T = pd.DatetimeIndex([pd.Timestamp(1990 + i // 12, i % 12 + 1, 15) for i in range(400)])


def mannks(method, x):
    kw = {"n_bootstrap": 200, "random_state": 1} if method in ("auto", "block_bootstrap") else {}
    return mk.trend_test(x, T[:len(x)], autocorr_method=method, **kw).p


M = {"No correction": pmk.original_test,
     "pyMannKendall hamed_rao": pmk.hamed_rao_modification_test,
     "pyMannKendall yue_wang": pmk.yue_wang_modification_test,
     "pyMannKendall yue_wang, lag=1": lambda x: pmk.yue_wang_modification_test(x, lag=1),
     "pyMannKendall trend_free_pre_whitening": pmk.trend_free_pre_whitening_modification_test,
     "pyMannKendall pre_whitening": pmk.pre_whitening_modification_test,
     "MannKS none": lambda x: mannks("none", x),
     "MannKS yue_wang": lambda x: mannks("yue_wang", x),
     "MannKS auto": lambda x: mannks("auto", x),
     "MannKS block_bootstrap": lambda x: mannks("block_bootstrap", x)}
S = sc.DESIGNS["series"]
AXES = S.active_axes(handles=("memory",))


def job(a):
    n, memory, rise, seed, m = a
    rng = np.random.default_rng([n, int(100 * memory), int(10 * rise), seed])
    hits = dict.fromkeys(M, 0)
    for _ in range(m):
        x = S.generate(rng, {**S.plain(AXES), "n": n, "memory": memory})[0] + rise * np.linspace(0, 1, n)
        for k, f in M.items():
            with quiet():
                r = f(x.copy())
            hits[k] += getattr(r, "p", r) <= 0.05
    return (n, memory, rise), m, hits


if __name__ == "__main__":
    sims, workers = int(sys.argv[1]), int(sys.argv[2])
    cases = [(n, phi, 0) for n in (60, 120) for phi in (0, 0.2, 0.4, 0.6, 0.8)] + [(60, 0, 1.0), (120, 0, 1.0)]
    tot = {c: [0, dict.fromkeys(M, 0)] for c in cases}
    with ProcessPoolExecutor(workers) as ex:
        for c, m, h in ex.map(job, [(*c, s, 25) for s in range(sims // 25) for c in cases]):
            tot[c][0] += m
            for k in M:
                tot[c][1][k] += h[k]
    out = [{"n": c[0], "memory": c[1], "rise": c[2], "sims": m, "rate": {k: h[k] / m for k in M}} for c, (m, h) in tot.items()]
    Path(__file__).with_name("trend_memory.json").write_text(json.dumps(out, indent=1))
    for n in (60, 120):
        rows = [r for r in out if r["n"] == n]
        print(f"\nn = {n} ({rows[0]['sims']} series each)   memory: " + "".join(f"{r['memory']:>7}" for r in rows[:5]) + "   finds a real trend")
        for k in M:
            print(f"{k:42s}" + "".join(f"{r['rate'][k]:7.0%}" for r in rows))
