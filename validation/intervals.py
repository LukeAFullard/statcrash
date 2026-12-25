"""Is check_interval right? Tables are made up from known recipes, so the truth is known by making thousands more.

    python validation/intervals.py [first seed] [recipes] [output.json]

For every recipe and analysis:
* truth: share of 1,000 fresh tables, with the same real effect, in which the 95% interval contains that effect;
* the check sees ONE table and says what that share is, and whether the interval is sound;
* the fair interval from that one table either contains the real effect or it does not. Over many recipes, 95% of them should.
"""

import json
import math
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np
import scipy.stats as st

import statcrash as sc

FRESH, RUNS = 1000, 400


def welch(a, b):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    s = math.sqrt(va + vb)
    df = s**4 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if s else 1
    e, h = b.mean() - a.mean(), st.t.ppf(0.975, df) * s
    return e, e - h, e + h


def one_sample(d):
    e, h = d.mean(), st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return e, e - h, e + h


def two(d, y):
    b = d["treat"] == "b"
    return y[~b], y[b]


def by_site(d, y):
    s, first, inv = np.unique(d["site"], return_index=True, return_inverse=True)
    return two({"treat": d["treat"][first]}, np.bincount(inv, y) / np.bincount(inv))


def line(x, y):
    r = st.linregress(x, y)
    h = st.t.ppf(0.975, len(x) - 2) * r.stderr
    return r.slope, r.slope - h, r.slope + h


def by_year(d, y):
    s, inv = np.unique(d["year"], return_inverse=True)
    return s, np.bincount(inv, y) / np.bincount(inv)


def differences(d):
    s, inv = np.unique(d["site"], return_inverse=True)
    b = d["treat"] == "b"
    mean = [np.bincount(inv, d["y"] * k) / np.bincount(inv, k * 1.0) for k in (b, ~b)]
    return mean[0] - mean[1]


def sen(x, y):
    r = st.theilslopes(y, x)
    return r.slope, r.low_slope, r.high_slope


def shares(d):
    a, b = two(d, d["y"].astype(float))
    e, h = b.mean() - a.mean(), 1.96 * math.sqrt(a.var() / len(a) + b.var() / len(b))
    return e, e - h, e + h


def resampled(d):
    a, b = two(d, d["y"])
    rng = np.random.default_rng(np.random.randint(2**31))
    m = [g[rng.integers(0, len(g), (200, len(g)))].mean(axis=1) for g in (b, a)]
    return b.mean() - a.mean(), *np.quantile(m[0] - m[1], [0.025, 0.975])


KINDS = {
    "difference by site": ("treat", "site", {"rows: t": lambda d: welch(*two(d, d["y"])), "rows: bootstrap": resampled,
                                             "site means: t": lambda d: welch(*by_site(d, d["y"]))}),
    "ratio by site": ("treat", "site", {"rows: t on logs": lambda d: np.exp(welch(*two(d, np.log(d["y"])))),
                                        "site means: t on logs": lambda d: np.exp(welch(*by_site(d, np.log(d["y"]))))}),
    "difference inside site": ("treat", "site", {"rows: t": lambda d: welch(*two(d, d["y"])), "site differences: t": lambda d: one_sample(differences(d))}),
    "trend over years": ("year", "year", {"rows: line": lambda d: line(d["year"], d["y"]), "year means: line": lambda d: line(*by_year(d, d["y"])),
                                          "year means: Sen": lambda d: sen(*by_year(d, d["y"]))}),
    "yes/no by site": ("treat", "site", {"rows: Wald": shares, "site shares: t": lambda d: welch(*by_site(d, d["y"]))}),
}


def recipe(kind, rng):
    k = int(rng.integers(10, 26))
    return dict(kind=kind, k=k, sizes=rng.integers(4, 16, k).tolist(), spread=float(rng.choice([0, 0, 0.3, 0.6, 1.0])),
                tail=str(rng.choice(["normal", "t4", "skewed"])), effect=float(rng.choice([0, 0.5, 1.0, 2.0])))


def make(r, rng):
    k, site, e = r["k"], np.repeat(np.arange(r["k"]), r["sizes"]), r["effect"]
    n = len(site)
    late = np.isin(np.arange(k), rng.permutation(k)[: k // 2])[site]
    shift = r["spread"] * rng.normal(size=k)[site]
    if r["kind"] == "difference inside site":
        late = (np.arange(n) - np.repeat(np.cumsum(r["sizes"]) - r["sizes"], r["sizes"])) % 2 == 1
        shift = shift + r["spread"] * rng.normal(size=k)[site] * late
    noise = {"normal": rng.normal(size=n), "t4": rng.standard_t(4, n) / math.sqrt(2), "skewed": (rng.exponential(size=n) - 1)}[r["tail"]]
    d = {"site": site, "treat": np.where(late, "b", "a")}
    if r["kind"] == "yes/no by site":
        d["y"] = (rng.random(n) < 1 / (1 + np.exp(0.8 - shift - e * late))).astype(int)
    elif r["kind"] == "trend over years":
        d = {"year": 2000 + site, "y": 20 + noise + shift + e * site / (k - 1)}
    elif r["kind"] == "ratio by site":
        d["y"] = np.exp(noise + shift + e * late)
    else:
        d["y"] = 20 + noise + shift + e * late
    return d


def true_value(r):
    if r["kind"] == "ratio by site":
        return math.exp(r["effect"])
    if r["kind"] == "trend over years":
        return r["effect"] / (r["k"] - 1)
    if r["kind"] == "yes/no by site":
        z = np.linspace(-6, 6, 2001)
        w = np.exp(-z * z / 2)
        a, b = (np.sum(w / (1 + np.exp(0.8 - r["spread"] * z - e))) / w.sum() for e in (0, r["effect"]))
        return float(b - a)
    return r["effect"]


def one(job):
    warnings.simplefilter("ignore")
    kind, seed = job
    rng = np.random.default_rng([seed, list(KINDS).index(kind)])
    r = recipe(kind, rng)
    column, keep, analyses = KINDS[kind]
    truth, hits, done = true_value(r), dict.fromkeys(analyses, 0), dict.fromkeys(analyses, 0)
    for _ in range(FRESH):
        d = make(r, rng)
        for name, f in analyses.items():
            _, lo, hi = f(d)
            hits[name] += lo <= truth <= hi
            done[name] += lo == lo
    d = make(r, rng)
    out = {"recipe": r, "seed": seed, "truth": truth, "analyses": {}}
    try:
        rep = sc.check_interval(analyses, d, column, keep, outcome="y", runs=RUNS, seed=seed, workers=1)
        bare = sc.check_interval(analyses, d, column, outcome="y", runs=RUNS, seed=seed, workers=1)
    except ValueError as e:
        return {**out, "error": str(e)}
    for x in rep.results:
        fair = None if x.fair is None else [float(v) for v in x.fair]
        out["analyses"][x.name] = {
            "true": hits[x.name] / max(done[x.name], 1), "said": x.contains, "range": list(x.range), "status": x.status,
            "own": list(x.reported[1:]), "fair": fair, "fair holds": None if fair is None else bool(fair[0] <= truth <= fair[1]),
            "measures": x.meaning and x.meaning.measure, "sure": x.meaning and x.meaning.sure, "asked": bool(bare.groupings), "bare": bare[x.name].status}
    return out


def table(done):
    rows = [(r, n, a) for r in done if "error" not in r for n, a in r["analyses"].items()]
    print(f"{len(done)} tables, {sum('error' in r for r in done)} refused, {len(rows)} intervals judged\n")
    print(f"{'':26}{'':24}{'number':>7}{'true':>7}{'said':>7}   {'sound':>6}{'unclear':>8}{'misses':>7}   fair interval holds")
    for kind, (_, _, analyses) in KINDS.items():
        for name in analyses:
            mine = [a for r, n, a in rows if n == name and r["recipe"]["kind"] == kind]
            if not mine:
                continue
            c = [sum(a["status"] == s for a in mine) for s in ("sound", "unclear", "misses")]
            f = [a["fair holds"] for a in mine if a["fair holds"] is not None]
            print(f"{kind:26}{name:24}{len(mine):7}{np.mean([a['true'] for a in mine]):7.1%}{np.mean([a['said'] for a in mine]):7.1%}   "
                  f"{c[0]:6}{c[1]:8}{c[2]:7}   {np.mean(f):.1%} of {len(f)}")
    good, bad = [a for _, _, a in rows if a["true"] >= 0.925], [a for _, _, a in rows if a["true"] < 0.85]
    f = [a["fair holds"] for _, _, a in rows if a["fair holds"] is not None]
    own = np.mean([a["true"] for _, _, a in rows])
    print(f"\nintervals that are really sound (92.5% or more): {len(good)}, of which called NOT SOUND: {sum(a['status'] == 'misses' for a in good)}")
    print(f"intervals that are really bad (under 85%): {len(bad)}, of which called sound: {sum(a['status'] == 'sound' for a in bad)}")
    print(f"without keep_together, of those bad ones: warned about {sum(a['asked'] or a['bare'] == 'misses' for a in bad)}")
    print(f"the intervals themselves contain the truth {own:.1%} of the time, the fair ones {np.mean(f):.1%} ({len(f)})")
    print(f"typical distance between what is said and the truth: {np.median([abs(a['said'] - a['true']) for _, _, a in rows]):.1%}")
    print(f"not measured in the right unit: {sum(not a['sure'] for _, _, a in rows)}")


if __name__ == "__main__":
    first, count = (int(v) for v in (*sys.argv[1:3], *("0", "40")[len(sys.argv) - 1:]))
    t0 = time.time()
    jobs = [(k, s) for s in range(first, first + count) for k in KINDS]
    with mp.get_context("fork").Pool() as pool:
        done = pool.map(one, jobs, chunksize=1)
    table(done)
    print(f"{time.time() - t0:.0f} s")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump(done, f)
