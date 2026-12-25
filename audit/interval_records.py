"""What does check_interval say about trends in real stream records? "By how much did it change per year?"

    python audit/interval_records.py <folder with .csv files> [every how many records] [output.json]

The same records as in audit/whole_analysis.py. Results below a detection limit are written as "<0.02", and each analysis replaces them by half
the limit, which is a common habit. Nothing is known about what really changed. The question is how often each interval would contain
a trend that is known because it was planted.
"""
import glob
import json
import multiprocessing as mp
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as st
from whole_analysis import L, V

import statcrash as sc


def records(path):
    d = pd.read_csv(path, low_memory=False)
    c = d["ResultDetectionConditionText"]
    d = d[c.isin(["Not Detected"]) | c.isna()].copy()
    below = d["ResultDetectionConditionText"].notna() & d[V].isna()
    d["number"] = pd.to_numeric(d[V], errors="coerce").where(~below, pd.to_numeric(d[L], errors="coerce"))
    d["below"] = below
    d["date"] = pd.to_datetime(d["ActivityStartDate"])
    for key, g in d[d.number > 0].dropna(subset=["date"]).groupby(["MonitoringLocationIdentifier", "USGSPCode"]):
        n = g.groupby(g.date.dt.year).size()
        keep = n[n >= 4].index
        g = g[g.date.dt.year.isin(keep)].sort_values("date")
        if len(keep) >= 10 and g.number.nunique() >= 5:
            value = [f"<{v:g}" if b else f"{v:g}" for v, b in zip(g.number, g.below)]
            yield "/".join(map(str, key)), pd.DataFrame({"date": g.date.to_numpy(), "value": value})


def numbers(d):
    below = d.value.str.startswith("<")
    return d.value.str.lstrip("<").astype(float) * np.where(below, 0.5, 1)


def when(d):
    return d.date.dt.year + (d.date.dt.dayofyear - 1) / 365.25


def line(x, y):
    r = st.linregress(x, y)
    h = st.t.ppf(0.975, len(x) - 2) * r.stderr
    return r.slope, r.slope - h, r.slope + h


def yearly(d):
    y = numbers(d).groupby(d.date.dt.year).median()
    return y.index.to_numpy(float), y.to_numpy()


def sen_samples(d):
    return st.theilslopes(numbers(d), when(d))


def sen_years(d):
    x, y = yearly(d)
    return st.theilslopes(y, x)


def line_samples(d):
    return line(when(d), np.log(numbers(d)))


def line_years(d):
    x, y = yearly(d)
    return line(x, np.log(y))


TESTS = {"Sen slope, all samples": sen_samples, "Sen slope, yearly medians": sen_years,
         "line through logs, all samples": line_samples, "line through logs, yearly medians": line_years}


def one(task):
    i, (name, d) = task
    warnings.filterwarnings("ignore")
    out = dict(record=name, samples=len(d), below=float(d.value.str.startswith("<").mean()))
    t0 = time.time()
    for k, f in TESTS.items():
        try:
            rep = sc.check_interval({k: f}, d, "date", "year", outcome="value", runs=400, workers=1, seed=i)
        except ValueError as e:
            out[k] = dict(error=str(e))
            continue
        x = rep.results[0]
        m = x.meaning
        out[k] = dict(contains=x.contains, range=list(x.range), status=x.status, own=list(x.reported), fair=x.fair and list(x.fair),
                      stretch=x.stretch, finds=x.finds, nothing=1 - x.rate, measures=m and [m.measure, m.per, m.sure], years=rep.scramble.n_blocks)
    return {**out, "seconds": time.time() - t0}


def summary(res):
    print(f"{len(res)} records; median {np.median([r['samples'] for r in res]):.0f} samples\n")
    groups = [("all records", res)] + [(text, [r for r in res if a <= r["below"] < b]) for text, a, b in (
        ("up to 5% of results below a limit", 0, 0.05), ("5% to 30%", 0.05, 0.3), ("30% to 60%", 0.3, 0.6), ("60% or more", 0.6, 1.01))]
    for text, some in groups:
        print(f"{text}: {len(some)} records")
        print(f"  {'':34}{'contains no trend':>19}{'a planted trend':>17}{'shows':>7}   sound  unclear  not sound  other")
        for k in TESTS:
            x = [r[k] for r in some if "error" not in r[k]]
            if not x:
                continue
            c = [sum(a["status"] == s for a in x) for s in ("sound", "unclear", "misses", "no answer")]
            shows = np.mean([1 if a["finds"] is None else a["finds"] for a in x])
            print(f"  {k:34}{np.mean([a['nothing'] for a in x]):19.1%}{np.mean([a['contains'] for a in x]):17.1%}{shows:7.0%}"
                  f"{c[0]:8}{c[1]:9}{c[2]:11}{c[3] + len(some) - len(x):7}")
        print()
    per = np.mean([bool(r[k].get("measures")) and r[k]["measures"][1] == "per year" for r in res for k in TESTS])
    print(f"recognised as a change per year: {per:.0%}")


if __name__ == "__main__":
    t0 = time.time()
    recs = [r for f in sorted(glob.glob(sys.argv[1] + "/*.csv")) for r in records(f)]
    recs = recs[:: int(sys.argv[2]) if len(sys.argv) > 2 else 1]
    with mp.get_context("fork").Pool() as pool:
        res = pool.map(one, list(enumerate(recs)), chunksize=1)
    summary(res)
    print(f"{time.time() - t0:.0f} s")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump(res, f)
