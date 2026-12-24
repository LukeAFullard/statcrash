"""Is the check of many tables right? Collections of tables are made up from known recipes, so the truth is known.

    python validation/many_tables.py [first seed] [collections of every kind and size]

* truth: how often the analysis reports p <= 0.05 in fresh tables of the same collection with nothing to find;
* in half of the collections, one table in four holds a real effect. How many of the tables that are left after allowing for the
  number of tables hold none, and how many real effects are found?
* the check is run once more without keep_together, to see whether it notices the missing blocks.
"""

import multiprocessing as mp
import sys
import time
import warnings

import numpy as np
import scipy.stats as st

import statcrash as sc


def halves(d):
    b = d["treat"] == "b"
    return d["y"][b], d["y"][~b]


def rows_t(d):
    return st.ttest_ind(*halves({**d, "y": np.log(d["y"])})).pvalue


def rows_chi2(d):
    a, b = halves(d)
    t = np.array([[np.sum(x == w) for w in ("yes", "no")] for x in (a, b)])
    return st.chi2_contingency(t, correction=False).pvalue if t.sum(axis=0).min() else 1.0


def block_means(d):
    y = np.log(d["y"]) if d["y"].dtype.kind == "f" else (d["y"] == "yes").astype(float)
    _, first, inv = np.unique(d["block"], return_index=True, return_inverse=True)
    m = np.bincount(inv, y) / np.bincount(inv)
    if np.ptp(m) == 0:
        return 1.0
    return st.ttest_ind(*halves({"y": m, "treat": d["treat"][first]})).pvalue


KINDS = {"numbers": {"rows": rows_t, "block means": block_means}, "yes/no": {"rows": rows_chi2, "block means": block_means}}


def make(kind, sizes, spread, rng, effect=0.0):
    k, block = len(sizes), np.repeat(np.arange(len(sizes)), sizes)
    late = np.isin(np.arange(k), rng.permutation(k)[: k // 2])[block]
    shift = spread * rng.normal(size=k)[block] + effect * late
    if kind == "numbers":
        y = np.exp(rng.normal(size=len(block)) + shift)
    else:
        y = np.where(rng.random(len(block)) < 1 / (1 + np.exp(-1.5 * shift)), "yes", "no")
    return {"y": y, "block": block, "treat": np.where(late, "b", "a")}


def one(task):
    seed, kind, n = task
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, n, len(kind)])
    shape, s = str(rng.choice(["none", "none", "same", "half", "varied"])), float(rng.choice([0.3, 0.6, 1.0]))
    spread = {"none": np.zeros(n), "same": np.full(n, s), "half": s * (np.arange(n) % 2), "varied": s * rng.gamma(1, 1, n)}[shape]
    sizes = [rng.integers(4, 14, rng.integers(8, 19)) for _ in range(n)]
    real = (rng.random(n) < 0.25) * bool(rng.integers(2)) * 1.5
    tests = KINDS[kind]
    truth = np.mean([[f(make(kind, z, v, rng)) <= 0.05 for f in tests.values()] for z, v in zip(sizes, spread)
                     for _ in range(-(-600 // n))], axis=0)
    data = {f"t{i}": make(kind, z, v, rng, e) for i, (z, v, e) in enumerate(zip(sizes, spread, real))}
    kw = dict(outcome="y", workers=1, seed=seed, sensitivity=False)
    rep = sc.check_analysis(tests, data, "treat", "block", seconds=6, **kw)
    bare = sc.check_analysis(tests, data, "treat", runs=max(20, 400 // n), **kw)
    out = []
    for r, t in zip(rep.results, truth):
        left = [int(x[1:]) for x in rep.holds_up(r.name)]
        out.append(dict(
            seed=seed, kind=kind, n=n, shape=shape, analysis=r.name, truth=t, said=r.rate, low=r.interval[0], high=r.interval[1],
            status=r.status, odd=r.name in rep.odd, effects=int(np.sum(real > 0)), left=len(left), wrong=sum(real[i] == 0 for i in left),
            fair=[x.fair[r.name] for x, e in zip(rep.tables, real) if e == 0], warned=bool(bare.groupings), asked=bool(bare.nested),
            naive=sum(x.reported[r.name] <= 0.05 for x, e in zip(rep.tables, real) if e == 0)))
    return out


def line(rows):
    a = {k: np.array([r[k] for r in rows]) for k in ("truth", "said", "low", "high", "status")}
    bad, good = a["truth"] >= 0.12, a["truth"] < 0.065
    inside = (a["truth"] >= a["low"] - 0.01) & (a["truth"] <= a["high"] + 0.01)

    def of(m, s):
        return f"{np.sum(a['status'][m] == s):3d}"
    return (f"truth {a['truth'].mean():5.1%} said {a['said'].mean():5.1%} | in range {inside.mean():4.0%}, above {np.mean(a['truth'] > a['high'] + 0.01):3.0%} | "
            f"bad (12% or more) {bad.sum():3d}: sound {of(bad, 'sound')}, unclear {of(bad, 'unclear')}, not sound {of(bad, 'false alarms')} | "
            f"sound (below 6.5%) {good.sum():3d}: sound {of(good, 'sound')}, unclear {of(good, 'unclear')}, not sound {of(good, 'false alarms')}")


if __name__ == "__main__":
    first, count = (int(v) for v in (sys.argv[1:3] + ["0", "12"][len(sys.argv) - 1 :]))
    t0, sizes = time.time(), (4, 12, 40)
    tasks = [(s, k, n) for n in reversed(sizes) for s in range(first, first + count) for k in KINDS]
    with mp.get_context("fork").Pool() as pool:
        rows = [x for part in pool.imap_unordered(one, tasks) for x in part]
    print(f"{len(tasks)} collections, {sum(t[2] for t in tasks)} tables\n")
    for n in sizes:
        print(f"{n:3d} tables: {line([r for r in rows if r['n'] == n])}")
    for k in KINDS:
        print(f"{k:10s}: {line([r for r in rows if r['kind'] == k])}")
    p = np.concatenate([r["fair"] for r in rows])
    print(f"\nTables with nothing to find: fair p <= 0.05 in {np.mean(p <= 0.05):.1%}, <= 0.01 in {np.mean(p <= 0.01):.1%} of {len(p)}")
    for name in ("rows", "block means"):
        s = [r for r in rows if r["analysis"] == name and r["effects"]]
        left, wrong, effects = (sum(r[k] for r in s) for k in ("left", "wrong", "effects"))
        share = np.mean([r["wrong"] / max(r["left"], 1) for r in s])
        print(f"{name}: {effects} tables with a real effect, {left - wrong} of them left after allowing for all tables; "
              f"false finds {wrong} ({share:.1%} of those left, averaged over collections)")
        none = [r for r in rows if r["analysis"] == name and not r["effects"]]
        print(f"  no effect anywhere: something left in {sum(r['left'] > 0 for r in none)} of {len(none)} collections; the analysis's "
              f"own p-values would have given {sum(r['naive'] for r in none)} false finds in {sum(r['n'] for r in none)} tables")
    t = [r for r in rows if r["analysis"] == "rows"]
    for words, m in (("blocks matter (12% or more)", [r for r in t if r["truth"] >= 0.12]), ("blocks do not matter", [r for r in t if r["shape"] == "none"])):
        print(f"keep_together left out, {words}: {sum(r['warned'] for r in m)} warned, {sum(not r['warned'] and r['asked'] for r in m)} asked, of {len(m)}")
    print(f"\n{time.time() - t0:.0f} s")
