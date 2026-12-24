"""Is check_analysis right? Tables are made up from known recipes, so the truth is known by making thousands more.

    python validation/whole_analysis.py [first seed] [recipes] [output.json]

For every recipe and analysis:
* truth: share of 1,000 fresh tables with no effect on which the analysis reports p <= 0.05;
* the check sees ONE table (half of them do hold a real effect of 100%), and says what that share is, whether the analysis is sound, and what it can find;
* the check is run again without keep_together, to see whether it notices the missing blocks;
* the change it says is found 80% of the time is planted in fresh tables, to see how often it really is.
"""

import json
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np
import scipy.stats as st

import statcrash as sc

FRESH, RUNS = 1000, 400


def two(d, y):
    b = d["treat"] == "b"
    return y[b], y[~b]


def rows_mw(d):
    return st.mannwhitneyu(*two(d, d["y"])).pvalue


def rows_careful(d):
    y = np.log(d["y"]) if d["y"].min() > 0 else d["y"]
    keep = abs(y - y.mean()) < 3 * y.std()
    a, b = two({"treat": d["treat"][keep]}, y[keep])
    if min(st.shapiro(a).pvalue, st.shapiro(b).pvalue) > 0.05:
        return st.ttest_ind(a, b, equal_var=False).pvalue
    return st.mannwhitneyu(a, b).pvalue


def block_means(d):
    y = np.log(d["y"]) if d["y"].min() > 0 else d["y"]
    s, first, inv = np.unique(d["site"], return_index=True, return_inverse=True)
    m = np.bincount(inv, y) / np.bincount(inv)
    return st.ttest_ind(*two({"treat": d["treat"][first]}, m)).pvalue


def inside_pairs(d):
    y = np.log(d["y"])
    s, inv = np.unique(d["site"], return_inverse=True)
    b = d["treat"] == "b"
    diff = [np.mean(y[(inv == i) & b]) - np.mean(y[(inv == i) & ~b]) for i in range(len(s))]
    return st.ttest_1samp(diff, 0).pvalue


def trend_rows(d):
    return st.kendalltau(d["year"], d["y"]).pvalue


def trend_blocks(d):
    s, inv = np.unique(d["year"], return_inverse=True)
    return st.kendalltau(s, np.bincount(inv, np.log(d["y"])) / np.bincount(inv)).pvalue


KINDS = {
    "treatment by site": (
        "treat",
        "site",
        {"rows: Mann-Whitney": rows_mw, "rows: careful": rows_careful, "site means: t-test": block_means},
    ),
    "yes/no by site": ("treat", "site", {"rows: Mann-Whitney": rows_mw, "site means: t-test": block_means}),
    "treatment inside site": (
        "treat",
        "site",
        {"rows: Mann-Whitney": rows_mw, "site differences: t-test": inside_pairs},
    ),
    "trend over years": ("year", "year", {"rows: Kendall": trend_rows, "year means: Kendall": trend_blocks}),
}


def recipe(kind, rng):
    k = int(rng.integers(10, 26))
    return dict(
        kind=kind,
        k=k,
        sizes=rng.integers(4, 16, k).tolist(),
        spread=float(rng.choice([0, 0, 0.3, 0.6, 1.0])),
        tail=str(rng.choice(["normal", "t4", "skewed"])),
    )


def make(r, rng, effect=0.0):
    """A fresh table. ``effect`` acts as the check plants it: a percentage, or a share of rows turned to yes."""
    k, site = r["k"], np.repeat(np.arange(r["k"]), r["sizes"])
    n = len(site)
    late = np.isin(np.arange(k), rng.permutation(k)[: k // 2])[site]
    if r["kind"] == "treatment inside site":
        late = (np.arange(n) - np.repeat(np.cumsum(r["sizes"]) - r["sizes"], r["sizes"])) % 2 == 1
        shift = r["spread"] * (rng.normal(size=k)[site] + rng.normal(size=k)[site] * late)
    else:
        shift = r["spread"] * rng.normal(size=k)[site]
    if r["kind"] == "yes/no by site":
        y = (rng.random(n) < 1 / (1 + np.exp(0.8 - 1.5 * shift))).astype(float)
        y = np.where(rng.random(n) < effect * late, 1.0, y)
    else:
        e = {
            "normal": rng.normal(size=n),
            "t4": rng.standard_t(4, n) / 2**0.5,
            "skewed": rng.exponential(size=n) - 1,
        }[r["tail"]]
        w = site / (k - 1) if r["kind"] == "trend over years" else late
        y = np.exp(e + shift) * (1 + effect) ** w if effect >= 0 else np.exp(e + shift) / (1 - effect) ** w
    d = {"y": y, "site": site, "treat": np.where(late, "b", "a")}
    if r["kind"] == "trend over years":
        d = {"y": y, "year": 2000 + site}
    return d


def one(task):
    seed, kind = task
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, 77])
    r = recipe(kind, rng)
    col, block, tests = KINDS[kind]
    hits = np.mean([[f(d) <= 0.05 for f in tests.values()] for d in (make(r, rng) for _ in range(FRESH))], axis=0)
    truth = dict(zip(tests, hits.tolist()))
    present = float(rng.choice([0, 0.5 if kind.startswith("yes") else 1.0]))
    data = make(r, rng, present)
    kw = dict(outcome="y", runs=RUNS, seed=seed, workers=1)
    rep = sc.check_analysis(tests, data, col, block, **kw)
    bare = sc.check_analysis(tests, data, col, None, sensitivity=False, **kw)
    out = []
    for x in rep.results:
        real = None
        if x.detects is not None and x.status == "sound":
            real = float(np.mean([tests[x.name](make(r, rng, x.detects)) <= 0.05 for _ in range(FRESH)]))
        out.append(
            dict(
                seed=seed,
                kind=kind,
                present=present,
                spread=r["spread"],
                tail=r["tail"],
                analysis=x.name,
                truth=truth[x.name],
                said=x.rate,
                nested=bare.nested,
                looked=bare.looked_at,
                low=x.interval[0],
                high=x.interval[1],
                status=x.status,
                fair=x.fair,
                detects=x.detects,
                really_found=real,
                warned=[g.by for g in bare.groupings],
                bare_said=bare[x.name].rate,
                best=rep.best,
                near=bool(rep.neighbours),
                bare_near=bool(bare.neighbours),
            )
        )
    return out


def summary(rows):
    a = {k: np.array([r[k] for r in rows]) for k in ("truth", "said", "spread", "status", "kind", "fair")}
    print(f"{len(rows)} analyses of {len({(r['seed'], r['kind']) for r in rows})} tables\n")
    print(
        f"{'truth':>16s} {'analyses':>9s} {'mean truth':>11s} {'mean said':>10s} {'typical miss':>13s} "
        f"{'accused':>8s} {'unclear':>10s}"
    )
    for lo, hi in ((0, 0.055), (0.055, 0.075), (0.075, 0.12), (0.12, 0.25), (0.25, 1)):
        m = (a["truth"] >= lo) & (a["truth"] < hi)
        if m.any():
            print(
                f"{lo:7.1%} to {hi:5.1%} {m.sum():9d} {a['truth'][m].mean():11.1%} {a['said'][m].mean():10.1%} "
                f"{np.median(abs(a['said'] - a['truth'])[m]):13.1%} {np.mean(a['status'][m] == 'false alarms'):8.0%} "
                f"{np.mean(a['status'][m] == 'unclear'):10.0%}"
            )
    here = np.array([r["present"] > 0 for r in rows])
    for m, words in ((~here, "no effect in the table"), (here, "a real effect in the table")):
        fine = m & (a["truth"] < 0.06)
        print(
            f"{words}: fair p <= 0.05 in {np.mean(a['fair'][m] <= 0.05):.1%} of {m.sum()}; sound analyses accused: "
            f"{np.sum(a['status'][fine] == 'false alarms')} of {fine.sum()}, called unclear: "
            f"{np.sum(a['status'][fine] == 'unclear')}"
        )
    inside = np.array([r["low"] - 0.01 <= r["truth"] <= r["high"] + 0.01 for r in rows])
    print(
        f"truth inside the range given (to 1 point): {inside.mean():.0%}; above it: "
        f"{np.mean(a['truth'] > np.array([r['high'] for r in rows]) + 0.01):.0%}"
    )
    tab = {}
    for r in rows:
        tab.setdefault((r["seed"], r["kind"]), []).append(r)
    print("\nkeep_together left out: how often are the missing blocks noticed?")
    for name, lo, hi in (
        ("blocks do not matter", 0, 0.06),
        ("rows analysis 7.5 to 12% wrong", 0.075, 0.12),
        ("12 to 25%", 0.12, 0.25),
        ("over 25%", 0.25, 1.01),
    ):
        t = [v for v in tab.values() if lo <= max(x["truth"] for x in v) < hi]
        if t:
            warned = sum(bool(v[0]["warned"]) for v in t)
            noted = sum(not v[0]["warned"] and bool(v[0]["nested"] or v[0]["looked"]) for v in t)
            print(f"  {name:32s} {len(t):3d} tables: {warned} warned, {noted} asked, {len(t) - warned - noted} silent")
    f = np.array([r["really_found"] for r in rows if r["really_found"] is not None])
    print(
        f"\nchange said to be found 80% of the time is really found: mean {f.mean():.0%}, middle 80% of cases "
        f"{np.quantile(f, 0.1):.0%} to {np.quantile(f, 0.9):.0%} ({len(f)} sound analyses)"
    )
    print(
        f"none found within the sizes tried: {sum(r['status'] == 'sound' and r['detects'] is None for r in rows)}"
    )
    print(
        f"warned of neighbouring blocks though blocks are independent: {np.mean([v[0]['near'] for v in tab.values()]):.1%}"
    )


if __name__ == "__main__":
    first, count = (int(v) for v in (sys.argv[1:3] + ["0", "40"][len(sys.argv) - 1 :]))
    t0 = time.time()
    with mp.get_context("fork").Pool() as pool:
        rows = [
            x
            for part in pool.imap_unordered(one, [(s, k) for s in range(first, first + count) for k in KINDS])
            for x in part
        ]
    rows.sort(key=lambda r: (r["seed"], r["kind"], r["analysis"]))
    summary(rows)
    print(f"\n{time.time() - t0:.0f} s")
    if len(sys.argv) > 3:
        json.dump(rows, open(sys.argv[3], "w"), indent=0)
