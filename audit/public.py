"""Audit of widely used Python packages. Every method is judged only on what it claims.

``normal``: the method openly requires normal data, so skewed or heavy-tailed data are not used against it.
Usage: python public.py [group or part of a name ...]     With names, only those are run, and public.json is updated.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pingouin as pg
import pymannkendall as pmk
import scikit_posthocs as sp
import scipy.stats as st
import statsmodels.stats.api as sms
from statsmodels.sandbox.stats.runs import runstest_1samp, runstest_2samp
from statsmodels.stats.diagnostic import acorr_ljungbox, acorr_lm, het_arch, lilliefors, normal_ad
from statsmodels.stats.nonparametric import rank_compare_2indep
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.stattools import omni_normtest
from statsmodels.tsa.stattools import bds, breakvar_heteroskedasticity_test

import statcrash as sc

T, K, P, A, C, N, S, X = "two-sample", "k-sample", "paired", "association", "centre", "normality", "series", "table"
J = {}


def add(group, name, f, design, normal=False, **kw):
    J[f"{group}: {name}"] = (group, f, design, {"assumes": ("normal",) if normal else (), **kw})


def long(g):
    return pd.DataFrame({"v": np.concatenate(g), "g": np.repeat(np.arange(len(g)), [len(x) for x in g])})


def smallest(m):
    m = np.asarray(m, float)
    return float(np.min(m[np.triu_indices(len(m), 1)]))


for n in ("alexandergovern", "bartlett", "f_oneway"):
    add("scipy", n, getattr(st, n), K, True)
for n in ("kruskal", "fligner", "levene", "median_test"):
    add("scipy", n, getattr(st, n), K)
add("scipy", "anderson_ksamp", lambda *g: st.anderson_ksamp(list(g)), K)
for n in ("ansari", "brunnermunzel", "cramervonmises_2samp", "epps_singleton_2samp", "ks_2samp", "mannwhitneyu", "mood",
          "ranksums"):
    add("scipy", n, getattr(st, n), T)
add("scipy", "ttest_ind", st.ttest_ind, T, True)
add("scipy", "ttest_ind (Welch)", lambda a, b: st.ttest_ind(a, b, equal_var=False), T, True)
add("scipy", "ttest_ind (trimmed)", lambda a, b: st.ttest_ind(a, b, trim=0.2), T)
for n in ("chatterjeexi", "kendalltau", "spearmanr"):
    add("scipy", n, getattr(st, n), A)
add("scipy", "somersd", st.somersd, A, max_n=50, sims=8000)         # very slow on larger samples
add("scipy", "pearsonr", st.pearsonr, A, True)
add("scipy", "linregress", st.linregress, A, True)
add("scipy", "ttest_rel", st.ttest_rel, P, True)
add("scipy", "wilcoxon", st.wilcoxon, P)
add("scipy", "ttest_1samp", lambda a: st.ttest_1samp(a, 0), C, True)
add("scipy", "quantile_test (median)", st.quantile_test, C)
for n in ("jarque_bera", "kurtosistest", "normaltest", "shapiro", "skewtest"):
    add("scipy", n, getattr(st, n), N, min_n=20)
add("scipy", "chi2_contingency", st.chi2_contingency, X)
add("scipy", "fisher_exact", st.fisher_exact, X)

add("statsmodels", "lilliefors", lilliefors, N)
add("statsmodels", "normal_ad", normal_ad, N)
add("statsmodels", "omni_normtest", omni_normtest, N, min_n=20)
add("statsmodels", "acorr_ljungbox", lambda x: float(acorr_ljungbox(x, lags=[min(10, len(x) // 5)])["lb_pvalue"].iloc[0]), S, min_n=20)
add("statsmodels", "acorr_lm", acorr_lm, S, min_n=30)
add("statsmodels", "het_arch", het_arch, S, min_n=30, varies_with=("offset",))
add("statsmodels", "bds", lambda x: float(np.ravel(bds(x)[1])[0]), S, min_n=50)
add("statsmodels", "breakvar_heteroskedasticity_test", breakvar_heteroskedasticity_test, S, True, min_n=30,
    varies_with=("offset",))                                         # expects residuals, which are centred on zero
add("statsmodels", "runstest_1samp", runstest_1samp, S)
add("statsmodels", "runstest_2samp", runstest_2samp, T)
add("statsmodels", "rank_compare_2indep", rank_compare_2indep, T)
add("statsmodels", "ztest", sms.ztest, T, True, min_n=30)
add("statsmodels", "anova_oneway (unequal variances)", lambda *g: anova_oneway(list(g)).pvalue, K, True)
add("statsmodels", "proportions_ztest", lambda t: sms.proportions_ztest(t[:, 0], t.sum(axis=1))[1], X)
add("statsmodels", "test_proportions_2indep", lambda t: sms.test_proportions_2indep(t[0, 0], t[0].sum(), t[1, 0], t[1].sum()).pvalue, X)

for m in ("pearson", "spearman", "kendall", "bicor", "percbend"):
    add("pingouin", f"corr ({m})", lambda a, b, m=m: pg.corr(a, b, method=m), A, m == "pearson")
add("pingouin", "mwu", pg.mwu, T)
add("pingouin", "ttest", pg.ttest, T, True)
add("pingouin", "wilcoxon", pg.wilcoxon, P)
add("pingouin", "kruskal", lambda *g: pg.kruskal(long(g), dv="v", between="g"), K)
add("pingouin", "welch_anova", lambda *g: pg.welch_anova(long(g), dv="v", between="g"), K, True)

for n, f in {"original_test": pmk.original_test, "hamed_rao_modification_test": pmk.hamed_rao_modification_test,
             "yue_wang_modification_test": pmk.yue_wang_modification_test,
             "yue_wang_modification_test (lag=1)": lambda x: pmk.yue_wang_modification_test(x, lag=1),
             "pre_whitening_modification_test": pmk.pre_whitening_modification_test,
             "trend_free_pre_whitening_modification_test": pmk.trend_free_pre_whitening_modification_test}.items():
    add("pymannkendall", n, f, S)
add("pymannkendall", "seasonal_test", pmk.seasonal_test, S, min_n=50, handles=("season",))
add("pymannkendall", "correlated_seasonal_test", pmk.correlated_seasonal_test, S, min_n=80, handles=("season",))
for n in ("hamed_rao", "yue_wang", "pre_whitening", "trend_free_pre_whitening"):
    add("pymannkendall-memory", n, getattr(pmk, n + "_modification_test"), S, handles=("memory",), min_n=30)

for n in ("dunn", "conover", "mannwhitney", "vanwaerden", "ttest"):
    add("scikit_posthocs", f"posthoc_{n} (Holm), any pair", lambda *g, n=n: smallest(
        getattr(sp, "posthoc_" + n)(list(g), p_adjust="holm")), K, n == "ttest")
for n in ("nemenyi", "dscf", "scheffe", "tamhane"):        # tukey_hsd takes up to 0.4 s a call: too slow to hunt
    if hasattr(sp, "posthoc_" + n):
        add("scikit_posthocs", f"posthoc_{n}, any pair", lambda *g, n=n: smallest(
            getattr(sp, "posthoc_" + n)(long(g), val_col="v", group_col="g")), K, n in ("scheffe", "tamhane"))


def run(name):
    group, f, d, kw = J[name]
    try:
        kw.setdefault("sims", {"scipy": 40000, "statsmodels": 20000}.get(group, 12000))
        r = sc.crash_test(f, d, name=name, workers=1, **kw)
        return name, r.to_dict(), r.text()
    except Exception as e:
        return name, None, f"{name}: could not be tested: {type(e).__name__}: {str(e)[:200]}"


if __name__ == "__main__":
    here = Path(__file__).parent
    want = sys.argv[1:]
    names = [n for n in J if not want or J[n][0] in want or any(w in n for w in want)]
    out, texts = {}, {}
    if want:
        out = json.loads((here / "public.json").read_text())
        old = (here / "public.txt").read_text()
        texts = {n: old[old.index(f"{n}: "):].split("simulated data sets")[0] + "simulated data sets" for n in out if f"{n}: " in old}
    with ProcessPoolExecutor(2) as ex:
        for fut in as_completed([ex.submit(run, n) for n in names]):
            name, res, text = fut.result()
            out[name], texts[name] = res, text
            print(f"{name:62s} {res['verdict'] if res else text[-150:]}", flush=True)
            (here / "public.json").write_text(json.dumps(out, indent=1, default=float))
            (here / "public.txt").write_text("\n\n".join(texts[k] for k in sorted(texts)))
