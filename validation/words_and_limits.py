"""The same check as whole_analysis.py, for measurements written as people write them: yes/no in words, categories and "<0.5".

    python validation/words_and_limits.py [first seed] [recipes]

It also checks the fair p-value on 600 tables with no effect for each kind of data.
"""

import multiprocessing as mp
import sys
import time

import numpy as np
import scipy.stats as st
import statcrash as sc
import whole_analysis as w


def counts(d):
    _, a = np.unique(d["treat"], return_inverse=True)
    _, b = np.unique(d["y"], return_inverse=True)
    t = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(t, (a, b), 1)
    return t


def rows_chi2(d):
    t = counts(d)
    return st.chi2_contingency(t, correction=False).pvalue if min(t.shape) > 1 else 1.0


def shares(word):
    def site_shares(d):
        _, first, inv = np.unique(d["site"], return_index=True, return_inverse=True)
        m = np.bincount(inv, d["y"] == word) / np.bincount(inv)
        return st.ttest_ind(*w.two({"treat": d["treat"][first]}, m)).pvalue

    return site_shares


def numbers(d):
    return np.array([float(str(v).lstrip("<")) for v in d["y"]])


def rows_limits(d):
    return st.mannwhitneyu(*w.two(d, numbers(d))).pvalue


def site_medians(d):
    y = numbers(d)
    s, first = np.unique(d["site"], return_index=True)
    m = np.array([np.median(y[d["site"] == i]) for i in s])
    return st.mannwhitneyu(*w.two({"treat": d["treat"][first]}, m)).pvalue


KINDS = {
    "yes/no in words": ("treat", "site", {"rows: chi-square": rows_chi2, "site shares: t-test": shares("yes")}),
    "three categories": ("treat", "site", {"rows: chi-square": rows_chi2, "site shares: t-test": shares("middle")}),
    "results below a limit": ("treat", "site", {"rows: Mann-Whitney": rows_limits, "site medians": site_medians}),
}


def make(r, rng, effect=0.0):
    k, site = r["k"], np.repeat(np.arange(r["k"]), r["sizes"])
    n = len(site)
    late = np.isin(np.arange(k), rng.permutation(k)[: k // 2])[site]
    if r["kind"] == "yes/no in words":
        yes = rng.random(n) < 1 / (1 + np.exp(0.8 - 1.5 * r["spread"] * rng.normal(size=k)[site]))
        y = np.where(yes | (rng.random(n) < effect * late), "yes", "no")
    elif r["kind"] == "three categories":
        score = np.array([0.0, 0.9, 0.0]) + 1.2 * r["spread"] * rng.normal(size=(k, 3))[site]
        c = np.argmax(score + rng.gumbel(size=(n, 3)), axis=1)
        hit = rng.random(n) < abs(effect) * late
        c = np.where(hit, 1, c) if effect >= 0 else np.where(hit & (c == 1), 2 * rng.integers(0, 2, n), c)
        y = np.array(["low", "middle", "high"])[c]
    else:
        y = np.exp(rng.normal(size=n) + r["spread"] * rng.normal(size=k)[site])
        y = y * (1 + effect) ** late if effect >= 0 else y / (1 - effect) ** late
        y = np.array(["<0.5" if v < 0.5 else f"{v:.3g}" for v in y])  # about a quarter of the results
    return {"y": y, "site": site, "treat": np.where(late, "b", "a")}


w.KINDS, w.make, w.FRESH, w.RUNS = KINDS, make, 600, 300

def fair(task):
    seed, kind = task
    rng = np.random.default_rng([seed, 99])
    r = w.recipe(kind, rng)
    f = next(iter(KINDS[kind][2].values()))
    return sc.repair_analysis(f, "treat", "site", B=99)(make(r, rng))


if __name__ == "__main__":
    first, count = (int(v) for v in (sys.argv[1:3] + ["0", "25"][len(sys.argv) - 1 :]))
    t0 = time.time()
    tasks = [(s, k) for s in range(first, first + count) for k in KINDS]
    with mp.get_context("fork").Pool() as pool:
        for kind in KINDS:
            p = np.array(pool.map(fair, [(s, kind) for s in range(600)]))
            print(f"{kind}: fair p <= 0.05 in {np.mean(p <= 0.05):.1%} of {len(p)} tables with no effect, <= 0.2 in {np.mean(p <= 0.2):.1%}")
        print(f"({time.time() - t0:.0f} s)\n", flush=True)
        rows = [x for part in pool.imap_unordered(w.one, tasks) for x in part]
    for kind in KINDS:
        some = [r for r in rows if r["kind"] == kind]
        print(f"{kind}: truth, said, status")
        for name in KINDS[kind][2]:
            s = [r for r in some if r["analysis"] == name]
            print(f"  {name:22s} mean truth {np.mean([r['truth'] for r in s]):5.1%}, mean said {np.mean([r['said'] for r in s]):5.1%}, "
                  f"truth above the range {np.mean([r['truth'] > r['high'] + 0.01 for r in s]):4.0%}, below {np.mean([r['truth'] < r['low'] - 0.01 for r in s]):4.0%}")
    print()
    w.summary(sorted(rows, key=lambda r: (r["seed"], r["kind"], r["analysis"])))
    print(f"\n{time.time() - t0:.0f} s")
