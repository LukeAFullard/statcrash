"""How often does statcrash accuse methods that are provably right? Expected: fewer than 1 run in 1000."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.stats as st

import statcrash as sc

warnings.filterwarnings("ignore")
rng0 = np.random.default_rng(5)


def sign_test(a, b):
    d = a - b
    k, n = int((d > 0).sum()), int((d != 0).sum())
    return st.binomtest(k, n).pvalue if n else 1.0


def f_test(a, b):
    f = a.var(ddof=1) / b.var(ddof=1)
    c = st.f.cdf(f, len(a) - 1, len(b) - 1)
    return 2 * min(c, 1 - c)


N, C = "normal", "continuous"
# method, design, what it must assume to be exact
EXACT = {
    "t test": (lambda a, b: st.ttest_ind(a, b).pvalue, "two-sample", (N, C)),
    "paired t": (lambda a, b: st.ttest_rel(a, b).pvalue, "paired", (N, C)),
    "one-sample t": (lambda a: st.ttest_1samp(a, 0).pvalue, "centre", (N, C)),
    "Pearson": (lambda a, b: st.pearsonr(a, b).pvalue, "association", (N, C)),
    "F test of variances": (f_test, "two-sample", (N, C)),
    "one-way ANOVA": (lambda *g: st.f_oneway(*g).pvalue, "k-sample", (N, C)),
    "exact rank-sum": (lambda a, b: st.mannwhitneyu(a, b, method="exact").pvalue, "two-sample", (C,)),
    "exact Kendall": (lambda a, b: st.kendalltau(a, b, method="exact").pvalue, "association", (C,)),
    "sign test": (sign_test, "paired", ()),
    "Fisher exact": (lambda t: st.fisher_exact(t).pvalue, "table", ()),
}


def job(a):
    name, seed = a
    f, d, ass = EXACT[name]
    r = sc.crash_test(f, d, assumes=ass, sims=8000, seed=seed, workers=1, witness=False, where=False,
                      max_n=80 if "exact" in name else 200)
    return name, not r.ok, r.unconfirmed, [b.change for b in r.serious_broken], [f"{x.simplest.rate:.3f}" for x in r.findings]


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(job, [(n, s) for s in range(seeds) for n in EXACT]))
    for n in EXACT:
        r = [x for x in res if x[0] == n]
        print(f"{n:22s} runs {len(r)}  accused {sum(x[1] for x in r)}  suspicions dropped at the fresh-data check "
              f"{sum(x[2] for x in r)}  {[x[3:] for x in r if x[1]][:2]}")
    print("total", len(res), "runs,", sum(x[1] for x in res), "accusations")
