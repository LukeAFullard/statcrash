"""What does check_analysis say about real stream records? "Did the second half of the record differ from the first?"

    python audit/whole_analysis.py <folder with .csv files> [output.json]

The files are ammonia and orthophosphate results from the US Water Quality Portal (see audit/real_data.py for the
address; here Missouri, Kansas and North Carolina, 2005 to 2020, which were not used while building the tool).
Every record with at least 10 years of at least 4 samples is used. Nothing is known about what really changed: the
question is how often each analysis would be wrong if nothing had, and whether the tool notices when it is not told
that samples from the same year belong together.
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

import statcrash as sc

V, L = "ResultMeasureValue", "DetectionQuantitationLimitMeasure/MeasureValue"


def records(path):
    d = pd.read_csv(path, low_memory=False)
    c = d["ResultDetectionConditionText"]
    d = d[c.isin(["Not Detected"]) | c.isna()].copy()
    below = d["ResultDetectionConditionText"].notna() & d[V].isna()
    d["value"] = pd.to_numeric(d[V], errors="coerce").where(~below, pd.to_numeric(d[L], errors="coerce"))
    d["date"] = pd.to_datetime(d["ActivityStartDate"])
    for key, g in d.dropna(subset=["value", "date"]).groupby(["MonitoringLocationIdentifier", "USGSPCode"]):
        n = g.groupby(g.date.dt.year).size()
        keep = n[n >= 4].index
        g = g[g.date.dt.year.isin(keep)].sort_values("date")
        if len(keep) >= 10 and g.value.nunique() >= 5:
            late = g.date.dt.year > keep[(len(keep) - 1) // 2]
            yield "/".join(map(str, key)), pd.DataFrame({
                "date": g.date.to_numpy(), "value": g.value.to_numpy(), "period": np.where(late, "after", "before")})


def split(d, x):
    return x[d.period == "after"], x[d.period == "before"]


def rows(d):
    return st.mannwhitneyu(*split(d, d.value)).pvalue


def careful(d):
    x = np.log(np.maximum(d.value, 1e-6))
    keep = np.abs(x - x.mean()) < 3 * x.std()
    a, b = split(d[keep], x[keep])
    if min(st.shapiro(a).pvalue, st.shapiro(b).pvalue) > 0.05:
        return st.ttest_ind(a, b, equal_var=False).pvalue
    return st.mannwhitneyu(a, b).pvalue


def season(d):
    return st.mannwhitneyu(*split(d, d.value - d.groupby(d.date.dt.month).value.transform("median"))).pvalue


def yearly(d):
    m = d.groupby(d.date.dt.year).agg(value=("value", "median"), period=("period", "first"))
    return st.mannwhitneyu(*split(m, m.value)).pvalue


TESTS = {"Mann-Whitney on all samples": rows, "outliers out, logs, normality check, test": careful,
         "season removed, Mann-Whitney": season, "yearly medians, Mann-Whitney": yearly}


def one(task):
    i, (name, d) = task
    warnings.filterwarnings("ignore")
    kw = dict(outcome="value", workers=1, seed=i)
    bare = sc.check_analysis({k: f for k, f in TESTS.items() if f is not yearly}, d, "period", runs=200,
                             sensitivity=False, **kw)
    full = sc.check_analysis(TESTS, d, "period", "year", runs=300, **kw)
    return dict(record=name, samples=len(d), years=full.scramble.n_blocks, warned=[g.by for g in bare.groupings],
                nested=bare.nested, bare=[r.rate for r in bare.results], near=full.neighbours,
                full=full.to_dict()["analyses"], sound=full.sound, best=full.best)


def summary(res):
    print(f"{len(res)} records; median {np.median([r['samples'] for r in res]):.0f} samples, "
          f"{np.median([r['years'] for r in res]):.0f} years\n")
    print("Years not mentioned (single samples scrambled):")
    print(f"  mean false alarms {np.mean([r['bare'] for r in res]):.1%}: looks fine")
    print(f"  the tool warns that years belong together in {np.mean(['year' in r['warned'] for r in res]):.0%} of records, "
          f"and mentions years in {np.mean(['year' in r['warned'] + r['nested'] for r in res]):.0%}\n")
    print("Whole years kept together:")
    print(f"  {'':42s} {'false alarms':>12s} {'middle half':>12s} {'sound':>6s} {'unclear':>8s} {'too many':>9s} "
          f"{'p<=.05':>7s} {'fair p<=.05':>12s} {'finds (median)':>15s}")
    for j, k in enumerate(TESTS):
        a = [r["full"][j] for r in res]
        v, s = np.array([x["rate"] for x in a]), [x["status"] for x in a]
        sure = [abs(x["detects"]) if x["detects"] is not None else 9 for x in a if x["status"] == "sound"]
        size = f"{np.median(sure):.0%}" if len(sure) > len(a) / 2 else "-"
        print(f"  {k:42s} {v.mean():12.1%} {np.quantile(v, .25):7.0%}-{np.quantile(v, .75):4.0%} "
              + "".join(f"{s.count(w) / len(s):{n}.0%}" for w, n in (("sound", 7), ("unclear", 9), ("false alarms", 10)))
              + f" {np.mean([x['reported'] <= .05 for x in a]):7.0%} {np.mean([x['fair_p'] <= .05 for x in a]):12.0%}"
              + f" {size:>14s}")
    print(f"\n  neighbouring years resemble each other in {np.mean([bool(r['near']) for r in res]):.0%} of records")


if __name__ == "__main__":
    t0 = time.time()
    recs = [r for f in sorted(glob.glob(sys.argv[1] + "/*.csv")) for r in records(f)]
    with mp.get_context("fork").Pool() as pool:
        res = pool.map(one, list(enumerate(recs)), chunksize=1)
    summary(res)
    print(f"\n{time.time() - t0:.0f} s")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            json.dump(res, f, default=float)
