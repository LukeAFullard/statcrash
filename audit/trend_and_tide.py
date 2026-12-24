"""Audit of MannKS and tide_lite, each judged on what it claims.

Not included, because a hunt needs tens of thousands of calls: fgta_wq (about 3 s a call) and the MannKS block bootstrap
(0.2 s a call), which trend_memory.py compares directly with the other ways of handling memory.
Usage: python trend_and_tide.py [part of a name ...]
"""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")
import MannKS as mk
import numpy as np
import pandas as pd
import tide_lite as tl

import statcrash as sc
from statcrash.designs import SHAPES, Axis, noise, record

MONTHLY = pd.DatetimeIndex([pd.Timestamp(1990 + i // 12, i % 12 + 1, 15) for i in range(400)])
J = {}


def nondetects(x):
    """Values tied at the minimum are reported the way a laboratory does: '<limit'."""
    low = x.min()
    if (x == low).sum() < 2:
        return x
    x = x - low + 1.0                              # keep the numbers positive, as concentrations are
    return mk.prepare_censored_data([f"<{1.0}" if v == 1.0 else float(v) for v in x])


J["MannKS: trend_test"] = (lambda x: mk.trend_test(x, MONTHLY[:len(x)]).p, "series", {})
J["MannKS: trend_test with nondetects"] = (lambda x: mk.trend_test(nondetects(x), MONTHLY[:len(x)]).p, "series", {})
J["MannKS: trend_test, mk_test_method='lwp'"] = (
    lambda x: mk.trend_test(nondetects(x), MONTHLY[:len(x)], mk_test_method="lwp").p, "series", {})
J["MannKS: seasonal_trend_test"] = (
    lambda x: mk.seasonal_trend_test(x, MONTHLY[:len(x)]).p, "series", {"handles": ("season",), "min_n": 80, "max_n": 300})
J["MannKS: seasonal_trend_test with nondetects"] = (
    lambda x: mk.seasonal_trend_test(nondetects(x), MONTHLY[:len(x)]).p, "series",
    {"handles": ("season",), "min_n": 80, "max_n": 300})
J["MannKS: check_seasonality"] = (lambda x: mk.check_seasonality(x, MONTHLY[:len(x)]).p_value, "series", {"min_n": 50})


# ---- tide_lite: is this year unusual compared with the site's own history?
def _site(rng, s):
    years = s["years"] + 1
    x = noise(rng, years * 12, s["shape"]) + s["between years"] * np.repeat(rng.normal(size=years), 12)
    x = x + s["season"] * np.sin(2 * np.pi * np.arange(years * 12) / 12)
    x = record(x, s["rounding"], s["floor"])
    return x[:-12], x[-12:]


def _shuffle_years(rng, args):
    y = np.concatenate(args).reshape(-1, 12)[rng.permutation(len(args[0]) // 12 + 1)].ravel()
    return y[:-12], y[-12:]


YEAR = sc.Design(
    "year against history", "the last year is an ordinary year for this site",
    {"years": Axis((8, 10, 15, 20, 30), 15), "between years": Axis((0, 0.3, 0.6, 1.0), 0), "season": Axis((0, 1.0, 2.0), 1.0),
     "shape": Axis(SHAPES, "normal", tag="normal", ordered=False),
     "rounding": Axis((0, 0.125, 0.25, 0.5, 1.0), 0, tag="continuous"),
     "floor": Axis((0, 0.1, 0.3, 0.5, 0.7), 0, tag="continuous")},
    _site, _shuffle_years, {"shift": lambda rng, s: (lambda h, y: (h, y + 5.0))(*_site(rng, s))},
    order_matters=True, size_axes=())


def tide(hist, year):
    n = len(hist)
    a = pd.DataFrame({"date": MONTHLY[:n], "value": hist})
    b = pd.DataFrame({"date": MONTHLY[n:n + 12], "value": year})
    return tl.test_treatment(tl.fit_historical(a, "date", "value", tl.TideConfig(n_bootstrap=500)), b, rng=7).p_value


J["tide_lite: test_treatment"] = (tide, YEAR, {"sims": 4000})


def run(name):
    f, d, kw = J[name]
    try:
        kw.setdefault("sims", 15000 if "seasonal_trend" not in name else 8000)
        r = sc.crash_test(f, d, name=name, workers=1, **kw)
        return name, r.to_dict(), r.text()
    except Exception as e:
        return name, None, f"{name}: could not be tested: {type(e).__name__}: {str(e)[:200]}"


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:
        rng = np.random.default_rng(0)
        for name, (f, d, kw) in J.items():
            d = sc.DESIGNS[d] if isinstance(d, str) else d
            s = d.plain(d.active_axes(handles=kw.get("handles", ()), min_n=kw.get("min_n", 8)))
            a = d.generate(rng, s)
            t = time.time()
            try:
                p = f(*a)
            except Exception as e:
                p = repr(e)[:150]
            print(f"{name:55s} {p}  {1000 * (time.time() - t):.0f} ms")
        raise SystemExit
    here, want = Path(__file__).parent, sys.argv[1:]
    out = json.loads((here / "trend_and_tide.json").read_text()) if want else {}
    texts = {n: v.pop("text") for n, v in out.items()}
    with ProcessPoolExecutor(2) as ex:
        for fut in as_completed([ex.submit(run, n) for n in J if not want or any(w in n for w in want)]):
            name, res, text = fut.result()
            out[name], texts[name] = res, text
            print(f"{name:55s} {res['verdict'] if res else text[-150:]}", flush=True)
            (here / "trend_and_tide.json").write_text(json.dumps({n: {**(v or {}), "text": texts[n]} for n, v in out.items()}, indent=1, default=float))
            (here / "trend_and_tide.txt").write_text("\n\n".join(texts[k] for k in sorted(texts)))
