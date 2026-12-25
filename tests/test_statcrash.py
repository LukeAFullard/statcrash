import json
import math
import signal
import time

import numpy as np
import pytest
from scipy import special as sp
from scipy import stats as st

import statcrash as sc
from statcrash.adapt import NoPValue, extract_p, infer_design
from statcrash.engine import (LIMITS, CallTimeout, Runner, Tally, _watched, clopper_pearson, evidence_above, evidence_below, run_batch)
from statcrash.hunt import covers

FAST = {"sims": 6000, "workers": 1, "seed": 1}


def t_test(a, b):
    return st.ttest_ind(a, b).pvalue


def no_doubling(a, b):
    """The classic slip: a one-sided p-value for a two-sided question."""
    return t_test(a, b) / 2


def forgets_ties(a, b):
    """Tie correction with the wrong sign: only wrong when values repeat."""
    n, m = len(a), len(b)
    x = np.concatenate([a, b])
    _, c = np.unique(x, return_counts=True)
    r = st.rankdata(x)
    N = n + m
    var = n * m / 12 * (N + 1) * (1 - (c ** 3 - c).sum() / (N ** 3 - N)) ** 3
    return 2 * sp.ndtr(-abs(r[:n].sum() - n * (N + 1) / 2) / np.sqrt(var)) if var > 0 else 1.0


@pytest.fixture(scope="module")
def ties_report():
    return sc.crash_test(forgets_ties, "two-sample", **FAST)


# ---------------------------------------------------------------- finding problems
def test_passes_a_correct_test():
    r = sc.crash_test(t_test, assumes=("normal", "continuous"), **FAST)
    assert r.ok and r.design.name == "two-sample" and not r.overcautious
    assert "no problem found" in r.text()


def test_finds_a_plain_false_alarm():
    r = sc.crash_test(no_doubling, assumes=("normal", "continuous"), **FAST)
    assert not r.ok
    f = r.findings[0]
    lo, hi = f.simplest.interval
    assert f.level == "ideal" and lo < 0.10 < hi + 0.02


def test_names_ties_as_the_cause(ties_report):
    r = ties_report
    assert not r.ok and all(f.level == "everyday" for f in r.findings)
    s = r.findings[0].simplest.scenario
    assert s["rounding"] or s["floor"]
    assert s["shape"] == "normal"                    # the irrelevant feature was removed
    w = r.findings[0].witness
    assert w["reported"] <= 0.01 and w["exact"] > 0.05


def test_witness_is_reproducible_by_hand(ties_report):
    w = ties_report.findings[0].witness
    assert forgets_ties(*w["data"]) == pytest.approx(w["reported"])


def test_reports_a_test_that_never_finds_anything():
    r = sc.crash_test(lambda a, b: 0.5 + 0.4 * t_test(a, b), "two-sample", **FAST)
    assert r.blind and not r.ok and "BLIND" in r.text()


def test_reports_a_wasteful_test_without_failing_it():
    r = sc.crash_test(lambda a, b: min(1.0, 5 * t_test(a, b)), "two-sample", assumes=("normal", "continuous"), **FAST)
    assert r.overcautious and r.ok


def test_dependence_on_units():
    def f(a, b):
        return 1.0 if abs(a.mean() - b.mean()) < 1e-5 else t_test(a, b)       # absolute tolerance
    r = sc.crash_test(f, "two-sample", assumes=("normal", "continuous"), **FAST)
    assert [b.family for b in r.serious_broken] == ["units"]
    ok = sc.crash_test(f, "two-sample", assumes=("normal", "continuous"), varies_with=("units",), **FAST)
    assert ok.ok


def test_overwriting_the_input_is_caught():
    def f(a, b):
        p = t_test(a, b)
        a -= 100.0
        return p
    r = sc.crash_test(f, "two-sample", assumes=("normal", "continuous"), **FAST)
    assert any(b.family == "input" for b in r.serious_broken)


def test_one_sided_test_is_not_blamed_for_being_one_sided():
    r = sc.crash_test(lambda a, b: st.ttest_ind(a, b, alternative="less").pvalue, "two-sample",
                      assumes=("normal", "continuous"), **FAST)
    assert r.ok and r.properties["swap"] is False


def test_failures_are_reported_not_raised():
    def f(a, b):
        if len(np.unique(np.concatenate([a, b]))) < len(a) + len(b):
            raise ValueError("ties not supported")
        return t_test(a, b)
    r = sc.crash_test(f, "two-sample", assumes=("normal",), **FAST)
    assert r.failures and "ties not supported" in r.failures[2] and "Gives no answer" in r.text()


def test_same_seed_same_report(ties_report):
    a, b = ties_report.to_dict(), sc.crash_test(forgets_ties, "two-sample", **FAST).to_dict()
    a.pop("seconds"), b.pop("seconds")
    assert json.dumps(a, default=float) == json.dumps(b, default=float)


def test_parallel_gives_the_same_answer_as_serial():
    kw = {**FAST, "witness": False}
    a, b = (sc.crash_test(forgets_ties, "two-sample", **{**kw, "workers": w}).to_dict() for w in (1, 3))
    a.pop("seconds"), b.pop("seconds")
    assert json.dumps(a, default=float) == json.dumps(b, default=float)


def test_assert_calibrated():
    sc.assert_calibrated(t_test, assumes=("normal", "continuous"), **FAST)
    with pytest.raises(AssertionError, match="FALSE ALARMS"):
        sc.assert_calibrated(no_doubling, assumes=("normal", "continuous"), **FAST)


# ---------------------------------------------------------------- repair
def test_repair_restores_the_error_rate():
    rng = np.random.default_rng(0)
    fixed = sc.repair(no_doubling, "two-sample", B=99)
    ps = np.array([fixed(rng.normal(size=10), rng.normal(size=12)) for _ in range(400)])
    assert (ps <= 0.05).mean() < 0.09
    assert fixed(rng.normal(size=12), rng.normal(size=12) + 4) <= 0.02


def test_repair_refuses_where_no_exact_answer_exists():
    with pytest.raises(ValueError):
        sc.repair(st.shapiro)


# ---------------------------------------------------------------- intervals
def test_interval_coverage():
    def good(x):
        h = st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean() - h, x.mean() + h

    def bad(x):
        h = 1.5 * x.std() / np.sqrt(len(x))
        return x.mean() - h, x.mean() + h
    kw = {"design": "population", "interval": True, "truth": sc.truth.mean, **FAST}
    assert sc.crash_test(good, assumes=("normal",), **kw).ok
    r = sc.crash_test(bad, assumes=("normal",), **kw)
    assert not r.ok and "misses the truth" in r.text()
    assert not sc.crash_test(good, **kw).ok           # skewed data defeat the ordinary t interval


@pytest.mark.parametrize("shape", sc.DESIGNS["population"].axes["shape"].levels)
def test_true_values(shape):
    from statcrash.designs import noise
    x = noise(np.random.default_rng(0), 400_000, shape)
    s = {"shape": shape}
    assert np.mean(x) == pytest.approx(sc.truth.mean(s), abs=0.01)
    for q in (0.1, 0.5, 0.95):
        assert np.mean(x < sc.truth.quantile(q)(s)) == pytest.approx(q, abs=0.004)


# ---------------------------------------------------------------- working out what a function tests
@pytest.mark.parametrize("f, name", [
    (st.ttest_ind, "two-sample"), (st.mannwhitneyu, "two-sample"), (st.levene, "two-sample"),
    (st.ttest_rel, "paired"), (st.wilcoxon, "paired"), (st.pearsonr, "association"),
    (st.kendalltau, "association"), (st.shapiro, "normality"), (lambda x: st.ttest_1samp(x, 0), "centre"),
    (lambda x: st.kendalltau(np.arange(len(x)), x), "series"), (st.fisher_exact, "table")])
def test_infer_design(f, name):
    assert infer_design(lambda *a: extract_p(f(*a))) == name


def test_infer_design_gives_up_on_random_answers():
    rng = np.random.default_rng(0)
    assert infer_design(lambda *a: rng.random()) is None


def test_extract_p():
    from collections import namedtuple
    assert extract_p(0.2) == 0.2
    assert extract_p((3.1, 0.04)) == 0.04
    assert extract_p({"p": 0.3}) == 0.3
    assert extract_p(st.ttest_ind([1, 2, 3], [2, 3, 5])) == st.ttest_ind([1, 2, 3], [2, 3, 5]).pvalue
    with pytest.raises(NoPValue):
        extract_p(namedtuple("Line", "slope intercept")(0.1, 0.2))
    with pytest.raises(NoPValue):
        extract_p(0.2, named=True)
    with pytest.raises(NoPValue):
        extract_p("nothing here")


def test_the_right_p_value_is_taken_or_none():
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"PR(>F)": [0.5, 0.01, np.nan]}, index=["age", "C(treat)", "Residual"])
    assert extract_p(table, about=["treat"]) == 0.01 and extract_p(table.iloc[1:]) == 0.01
    named = pd.DataFrame({"names": ["Intercept", "age", "treat"], "pval": [0.9, 0.5, 0.01]})
    assert extract_p(named, about=["treat"]) == 0.01 and extract_p(named.iloc[:2]) == 0.5
    for several in (table, named, {"pvalue": np.array([0.2, 0.3])}):
        with pytest.raises(NoPValue, match="p-values"):
            extract_p(several)
    levels = pd.DataFrame({"p": [0.1, 0.2]}, index=["g[T.treat]", "treat[T.g]"])   # names of levels are not columns
    assert extract_p(levels, about=["treat"]) == 0.2


def test_a_regression_gives_the_p_value_of_the_column_in_question():
    pd = pytest.importorskip("pandas")
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"y": rng.normal(size=90), "age": rng.normal(size=90), "g": np.tile(["a", "b", "c"], 30),
                      "two": np.repeat(["u", "v"], 45)})
    m = smf.ols("y ~ age + g + two", d).fit()
    assert extract_p(m, about=["two"]) == m.pvalues["two[T.v]"] and extract_p(m, about=["age"]) == m.pvalues["age"]
    joint = m.f_test("g[T.b] = 0, g[T.c] = 0").pvalue                             # three groups: one test for all of them
    assert extract_p(m, about=["g"]) == pytest.approx(float(joint))
    assert extract_p(smf.ols("y ~ age", d).fit()) == smf.ols("y ~ age", d).fit().pvalues["age"]
    with pytest.raises(NoPValue, match="several"):
        extract_p(smf.ols("y ~ age * two", d).fit(), about=["two"])


def test_scan_finds_tests_and_skips_descriptions():
    import types
    m = types.ModuleType("m")
    m.good = lambda a, b: st.ttest_ind(a, b)
    m.describe = lambda a: float(np.mean(a))
    got = sc.scan(m, sims=6000, workers=1, assumes=("normal", "continuous"))
    assert list(got) == ["good"] and got["good"].ok


# ---------------------------------------------------------------- the null worlds
@pytest.mark.parametrize("name", [n for n, d in sc.DESIGNS.items() if d.permute])
def test_rearranging_keeps_the_data(name):
    d, rng = sc.DESIGNS[name], np.random.default_rng(0)
    a = d.generate(rng, d.plain(d.active_axes()))
    b = d.permute(rng, a)
    assert [x.shape for x in a] == [x.shape for x in b]
    if name not in ("table", "centre"):
        assert np.allclose(np.sort(np.concatenate(a)), np.sort(np.concatenate(b)))
    if name == "table":
        assert (a[0].sum(axis=0) == b[0].sum(axis=0)).all() and (a[0].sum(axis=1) == b[0].sum(axis=1)).all()


def test_floor_and_rounding_make_ties():
    d = sc.DESIGNS["two-sample"]
    s = {**d.plain(d.active_axes()), "floor": 0.5}
    x = np.concatenate(d.generate(np.random.default_rng(0), s))
    assert (x == x.min()).mean() == pytest.approx(0.5, abs=0.03)


# ---------------------------------------------------------------- the evidence
def test_evidence_is_honest_under_constant_peeking():
    """At the limit itself, evidence of 20 or more should ever appear in at most 1 run in 20."""
    rng, wrong = np.random.default_rng(0), 0
    for _ in range(400):
        k = np.cumsum(rng.random(2000) < LIMITS[0])
        wrong += any(evidence_above(int(k[n - 1]), n, LIMITS[0]) > math.log(20) for n in range(25, 2001, 25))
    assert wrong / 400 <= 0.05


def test_evidence_points_the_right_way():
    assert evidence_above(200, 1000, 0.075) > 20 > 0 > evidence_above(50, 1000, 0.075)
    assert evidence_below(20, 1000, 0.075) > 10 and evidence_below(100, 1000, 0.075) < 0


def test_clopper_pearson_matches_scipy():
    for k, n in ((0, 20), (3, 50), (50, 1000), (20, 20)):
        ci = st.binomtest(k, n).proportion_ci(0.99)
        assert clopper_pearson(k, n, 0.99) == pytest.approx((ci.low, ci.high), abs=1e-6)


@pytest.mark.parametrize("system", ["with signals", "without, such as Windows"])
def test_slow_functions_are_stopped(system, monkeypatch):
    if system != "with signals":
        monkeypatch.delattr(signal, "SIGALRM", raising=False)

    def stuck(x):
        while True:
            pass
    t = run_batch(stuck, lambda rng: (rng.normal(size=5),), 0, 10, limit=0.2)
    assert t.failed == 3 and "no answer after 0.2 s" in t.error


def test_a_time_limit_never_strikes_too_late():
    """Work that ends just when its time is up is either stopped or left alone. Nothing may go off afterwards."""
    def work(seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            pass

    def is_stopped(seconds):
        try:
            with _watched(0.02):
                work(seconds)
        except CallTimeout:
            return True
        work(0.002)  # a late strike would hit here
        return False

    assert is_stopped(20) and not is_stopped(0)
    for i in range(60):
        is_stopped(0.02 + i * 0.001)
    work(0.2)


def test_covers_groups_ties_and_mirrors_sizes():
    d = sc.DESIGNS["two-sample"]
    axes = d.active_axes()
    p = d.plain(axes)
    assert covers(axes, {**p, "rounding": 0.5}, {**p, "floor": 0.3})
    assert not covers(axes, {**p, "rounding": 0.5}, {**p, "shape": "skewed"})
    assert covers(axes, {**p, "n1": 10}, {**p, "n2": 8})
    assert not covers(axes, {**p, "n1": 10}, {**p, "n2": 15})


def test_runner_counts_failures_as_no_alarm():
    with Runner(lambda a, b: math.nan, sc.DESIGNS["two-sample"], workers=1) as r:
        t = r.many([sc.DESIGNS["two-sample"].plain(sc.DESIGNS["two-sample"].axes)], 50)[0]
    assert (t.n, t.failed, t.hits) == (50, 50, [0, 0])
    assert Tally().score() >= 1


def test_command_line(tmp_path, capsys):
    from statcrash.cli import main
    out = tmp_path / "r.json"
    code = main(["scipy.stats:ttest_ind", "--assumes", "normal", "continuous", "--sims", "6000", "--json", str(out)])
    assert code == 0 and "no problem found" in capsys.readouterr().out
    assert json.loads(out.read_text())["ttest_ind"]["ok"] is True


def test_assuming_normal_data_excludes_piled_up_values():
    axes = sc.DESIGNS["two-sample"].active_axes(assumes=("normal",))
    assert "floor" not in axes and "shape" not in axes and "rounding" in axes


def test_a_seasonality_test_is_not_called_blind():
    def f(x):
        return st.kruskal(*[x[i::12] for i in range(12)]).pvalue
    r = sc.crash_test(f, "series", min_n=50, **FAST)
    assert r.ok and r.power["yearly cycle"] > 0.95 and r.power["trend"] < 0.2


def rank_p(a, b):
    return st.mannwhitneyu(a, b, method="asymptotic").pvalue


def test_verdict_says_how_widespread_a_problem_is():
    def one_corner(a, b):                       # wrong only for small first groups with over half the values tied
        p = rank_p(a, b)
        z = np.concatenate([a, b])
        return p / 3 if len(a) <= 10 and np.mean(z == z.min()) > 0.5 else p

    narrow = sc.crash_test(one_corner, "two-sample", sims=20000, workers=1)
    assert not narrow.ok and "in particular cases" in narrow.text().splitlines()[0]
    assert not narrow.overall.widespread and narrow.findings[0].simplest.rate > 2 * narrow.overall.rates[0]
    wide = sc.crash_test(lambda a, b: rank_p(a, b) / 4, "two-sample", sims=6000, workers=1)
    assert wide.overall.widespread and wide.to_dict()["overall"]["rate"] > 0.1


def test_custom_design_is_never_cut_into():
    years = sc.Design("whole years", "every year is alike", {"n": sc.designs.Axis((4, 6, 8), 6)},
                      lambda rng, s: (np.repeat(rng.normal(size=s["n"]), 12),),
                      lambda rng, a: (a[0].reshape(-1, 12)[rng.permutation(len(a[0]) // 12)].ravel(),),
                      order_matters=True)

    def f(x):                                    # treats the 12 months of a year as if they were independent
        y = x.reshape(-1, 12)
        half = len(y) // 2
        return st.ttest_ind(y[:half].ravel(), y[half:].ravel()).pvalue

    r = sc.crash_test(f, years, min_n=4, sims=6000, workers=1)
    assert r.findings and r.findings[0].witness and len(r.findings[0].witness["data"][0]) % 12 == 0


def test_a_table_of_counts_is_not_called_ideal_data():
    def pooled_z(t):
        (a, b), (c, d) = np.asarray(t, float)
        p = (a + c) / (a + b + c + d)
        return 2 * st.norm.sf(abs(a / (a + b) - c / (c + d)) / math.sqrt(p * (1 - p) * (1 / (a + b) + 1 / (c + d))))

    r = sc.crash_test(pooled_z, "table", sims=20000, workers=1)
    assert r.findings and all(f.level == "everyday" for f in r.findings)
