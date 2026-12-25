"""Does the fair interval contain the true change 95% of the time, whatever the analysis?

    python validation/fair_intervals.py [tables of each kind] [first seed] [output.json]

The fair interval holds every change that passes a test. So it contains the true change exactly when the true change passes, and only
that one test is needed for each made-up table. This allows many more tables than validation/intervals.py, which runs the full search.
"""

import collections
import json
import math
import multiprocessing as mp
import sys
import time
import warnings

import intervals as V
import numpy as np

from statcrash import intervals as I
from statcrash import table as T
from statcrash.engine import quiet

LIMIT = 0.6  # of measurements that go down to about 0.05; reported as half of it


def logs(d):
    return np.log(np.where(d["y"] == LIMIT, LIMIT / 2, d["y"]))


def shrunk(d):
    e, lo, hi = V.welch(*V.two(d, d["y"]))
    return 0.6 * e, 0.6 * e - (e - lo), 0.6 * e + (hi - e)


def only_if_significant(d):
    e, lo, hi = V.welch(*V.two(d, d["y"]))
    return (0.0, lo - e, hi - e) if lo < 0 < hi else (e, lo, hi)


def always_the_same_width(d):
    a, b = V.two(d, d["y"])
    e = b.mean() - a.mean()
    return e, e - 0.3, e + 0.3


HIDDEN = {  # name: (made like, analyses)
    "values below a limit": ("ratio by site", {"rows: half the limit": lambda d: V.welch(*V.two(d, logs(d))),
                                               "site means: half the limit": lambda d: V.welch(*V.by_site(d, logs(d)))}),
    "bad on purpose": ("difference by site", {"shrunk to 60%": shrunk, "0 if not significant": only_if_significant,
                                              "always the same width": always_the_same_width}),
}
KINDS = {k: (k, v[2]) for k, v in V.KINDS.items()} | HIDDEN


def one(job):
    warnings.simplefilter("ignore")
    kind, seed, runs = job
    like, analyses = KINDS[kind]
    rng = np.random.default_rng([seed, 11, list(KINDS).index(kind)])
    r = V.recipe(like, rng)
    d = V.make(r, rng)
    limited = kind == "values below a limit"
    how, measures = {"ratio by site": ("multiply", "log ratio" if limited else "ratio"), "yes/no by site": ("risk", "difference")}.get(
        like, ("add", "difference"))
    column, keep, _ = V.KINDS[like]
    if limited:
        d = {**d, "y": np.array([f"<{LIMIT}" if v < LIMIT else repr(float(v)) for v in d["y"]], object)}

        def read(d):
            return {**d, "y": np.array([LIMIT if str(v).startswith("<") else float(v) for v in d["y"]])}
    else:
        def read(d):
            return d
    scramble = T.Scramble(d, [column], *T.block_codes(d, keep), None, "y")
    change = I.Change(d, "y", scramble, how)
    unit = 1.0 / (r["k"] - 1) if like == "trend over years" else -1.0 if str(change.plant.target) == "a" else 1.0
    m = I.Meaning(how, measures, unit, exact=how != "risk" and not limited and kind != "bad on purpose")
    truth = r["effect"] if how == "multiply" else V.true_value(r)
    size, out = truth / unit, {}
    for name, f in analyses.items():
        own = np.array(f(read(d)))
        without, back, got = I._Without(d, change, float(I._on_scale(own, m)[0]) / unit), I._fixed(change, size), []
        with quiet():
            for j in range(runs):
                g = np.random.default_rng([seed, j])
                got.append(I._ci(lambda t, f=f: f(read(t)), back(scramble.draw(g, without.table(size, g)), 1, g))[0])
        got = np.array(got)
        aim = I._typical(got, m, truth)
        s = I._stretch(got, m, aim, True)
        need = np.sort(np.where(np.isnan(s), np.inf, s))[math.ceil((runs + 1) * 0.95 - 1e-9) - 1]
        mine = I._on_scale(own, m)
        out[name] = bool(I._stretch(own, m, aim, True) <= need), bool(mine[1] <= truth <= mine[2])
    return kind, r, out


def table(done):
    print(f"{'':24}{'':28}{'fair':>6}{'own':>7}   fair, by size of effect" + " " * 17 + "fair, by difference between blocks")
    everything = []
    for kind, (_, analyses) in KINDS.items():
        mine = [(r, out) for k, r, out in done if k == kind]
        for name in analyses:
            by = {k: collections.defaultdict(list) for k in ("effect", "spread")}
            for r, out in mine:
                everything.append(out[name][0])
                for k in by:
                    by[k][r[k]].append(out[name][0])
            say = ["  ".join(f"{v:g}: {np.mean(x):.0%}" for v, x in sorted(by[k].items())) for k in by]
            print(f"{kind:24}{name:28}{np.mean([o[name][0] for _, o in mine]):6.1%}{np.mean([o[name][1] for _, o in mine]):7.1%}   {say[0]:<41}{say[1]}")
    print(f"\nall together: {np.mean(everything):.1%} of {len(everything)}, from {len(done)} tables")


if __name__ == "__main__":
    count, first = (int(v) for v in (*sys.argv[1:3], *("1000", "0")[len(sys.argv) - 1:]))
    t0 = time.time()
    jobs = [(k, s, 99) for s in range(first, first + count) for k in KINDS]
    with mp.get_context("fork").Pool() as pool:
        done = pool.map(one, jobs, chunksize=8)
    table(done)
    print(f"{time.time() - t0:.0f} s")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump([{"kind": k, "recipe": r, "holds": out} for k, r, out in done], f)
