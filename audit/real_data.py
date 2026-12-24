"""Do the failures happen with real measurements?

Every USGS stream record of orthophosphate and ammonia in Ohio, 2005-2020, with at least 60 samples is split
at random into two groups. Since chance alone decides who goes where, there is no difference to find,
and a sound test should say "significant" about 5% of the time.

Usage: python real_data.py output.json results1.csv [results2.csv ...]     (the download address is in the README)

Ohio was looked at while the tool was being finished. Virginia and Iowa were downloaded afterwards, as a fresh check.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

import statcrash.engine
from cvm_fixed import fixed

warnings.filterwarnings("ignore")
V, L = "ResultMeasureValue", "DetectionQuantitationLimitMeasure/MeasureValue"
TESTS = {
    "Mann-Whitney": lambda a, b: st.mannwhitneyu(a, b).pvalue,
    "Kolmogorov-Smirnov": lambda a, b: st.ks_2samp(a, b).pvalue,
    "Cramer-von Mises": lambda a, b: st.cramervonmises_2samp(a, b).pvalue,
    "Cramer-von Mises, fixed": fixed,
    "Ansari-Bradley": lambda a, b: st.ansari(a, b).pvalue,
    "Epps-Singleton": lambda a, b: st.epps_singleton_2samp(a, b).pvalue,
    "Fligner-Killeen": lambda a, b: st.fligner(a, b).pvalue,
    "Levene": lambda a, b: st.levene(a, b).pvalue,
    "Mood": lambda a, b: st.mood(a, b).pvalue,
}


def records(path):
    d = pd.read_csv(path, low_memory=False)
    d = d[d["ResultDetectionConditionText"].isin(["Not Detected"]) | d["ResultDetectionConditionText"].isna()].copy()
    nd = d["ResultDetectionConditionText"].notna() & d[V].isna()
    d["v"] = pd.to_numeric(d[V], errors="coerce").where(~nd, pd.to_numeric(d[L], errors="coerce"))
    d["nd"] = nd
    d = d.dropna(subset=["v"])
    keys = ["MonitoringLocationIdentifier", "USGSPCode"]
    for k, g in d.groupby(keys):
        if len(g) >= 60 and g.v.nunique() >= 5:
            x = g.v.to_numpy()[:300]
            yield "/".join(map(str, k)), x, float(np.mean(x == x.min()))


def job(a):
    i, (name, x, low), share = a
    rng = np.random.default_rng([i, int(100 * share)])
    n1 = max(8, int(round(share * len(x))))
    out = {}
    m = 200
    hits, bad = dict.fromkeys(TESTS, 0), dict.fromkeys(TESTS, 0)
    with statcrash.engine.quiet():
        for _ in range(m):
            z = rng.permutation(x)
            for t, f in TESTS.items():
                try:
                    p = f(z[:n1], z[n1:])
                except Exception:
                    p = np.nan
                bad[t] += not np.isfinite(p)
                hits[t] += p <= 0.05
    return {"record": name, "n": len(x), "lowest_share": low, "split": share, "rate": {t: hits[t] / m for t in TESTS},
            "no_answer": {t: bad[t] / m for t in TESTS}}


if __name__ == "__main__":
    recs = [r for path in sys.argv[2:] for r in records(path)]
    print(len(recs), "records; share of values at the lowest level: median",
          round(float(np.median([r[2] for r in recs])), 2))
    pick = recs if len(recs) <= 80 else [recs[i] for i in np.random.default_rng(0).choice(len(recs), 80, replace=False)]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, [(i, r, s) for i, r in enumerate(pick) for s in (0.5, 0.2)]))
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    for s in (0.5, 0.2):
        q = [r for r in res if r["split"] == s]
        print(f"\nsplit {s:.0%} / {1 - s:.0%}, {len(q)} records x 200 random splits")
        print(f"{'':24s}  mean false alarms   records above 10%    worst record")
        for t in TESTS:
            v = np.array([r["rate"][t] for r in q])
            print(f"{t:24s}  {v.mean():8.1%}           {np.mean(v > 0.10):8.0%}  {v.max():8.0%}")
