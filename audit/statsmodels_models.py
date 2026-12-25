"""Two models from the documentation of statsmodels, on the data used there. The models work as they should: the question is which
of them suits repeated measurements.

    python audit/statsmodels_models.py [epilepsy | pigs]       (downloads the data through statsmodels)

* epilepsy: https://www.statsmodels.org/stable/gee.html, a trial in which 59 patients were counted four times each;
* pigs: https://www.statsmodels.org/stable/mixed_linear.html, 72 pigs weighed every week. That page models growth. The question
  whether copper in the feed changes growth is added here.
"""
import sys
import warnings

import numpy as np  # noqa: F401  (used in the formulas)
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import statcrash as sc

warnings.filterwarnings("ignore")


def epilepsy():
    d = sm.datasets.get_rdataset("epil", package="MASS").data[["y", "trt", "base", "age", "subject", "period"]]
    formula, poisson = "y ~ age + trt + base", sm.families.Poisson()

    def gee(d, **kw):
        return smf.gee(formula, "subject", d, cov_struct=sm.cov_struct.Exchangeable(), family=poisson).fit(**kw)

    def totals(d):
        one = d.groupby("subject").agg(y=("y", "sum"), age=("age", "first"), trt=("trt", "first"), base=("base", "first"))
        return smf.ols("np.log(y + 1) ~ age + trt + np.log(base)", one).fit()

    tests = {
        "Poisson regression, visits separate": lambda d: smf.glm(formula, d, family=poisson).fit(),
        "GEE, as documented": gee,
        "GEE, bias-reduced": lambda d: gee(d, cov_type="bias_reduced"),
        "one total per patient, logs": totals,
    }
    print(sc.check_analysis(tests, d, "trt", "subject", outcome="y", runs=2000))
    print("\n\n--- the same without saying that visits belong to patients\n")
    print(sc.check_analysis(tests, d, "trt", outcome="y", runs=400, sensitivity=False))


def pigs():
    d = sm.datasets.get_rdataset("dietox", "geepack").data
    d = d.assign(copper=d.Cu.str[2:].astype(float))[["Pig", "Litter", "Time", "copper", "Weight"]]

    def mixed(d, **kw):
        return smf.mixedlm("Weight ~ Time * copper", d, groups=d["Pig"], **kw).fit(method=["lbfgs"]).pvalues["Time:copper"]

    def growth(d):
        t = d.Time - d.groupby("Pig").Time.transform("mean")
        b = (t * d.Weight).groupby(d.Pig).sum() / (t**2).groupby(d.Pig).sum()
        return smf.ols("b ~ copper", pd.DataFrame({"b": b, "copper": d.groupby("Pig").copper.first()})).fit().pvalues["copper"]

    tests = {
        "mixed model, a level for each pig": mixed,
        "mixed model, a level and a growth rate": lambda d: mixed(d, re_formula="~Time"),
        "one growth rate per pig": growth,
    }
    print(sc.check_analysis(tests, d.assign(copper=d.copper / 100), "copper", "Pig", outcome="Weight", runs=600, sensitivity=False))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["epilepsy", "pigs"]:
        print(f"===== {name}\n")
        {"epilepsy": epilepsy, "pigs": pigs}[name]()
        print("\n")
