"""Checks of check_interval: finding the interval, what it measures, how often it holds the truth, and the fair interval."""
import json
import math
from collections import namedtuple

import numpy as np
import pytest

import statcrash as sc
from statcrash import analysis as A
from statcrash import intervals as I
from statcrash import table as T
from statcrash.adapt import NoInterval, extract_interval

pd = pytest.importorskip("pandas")
st = pytest.importorskip("scipy.stats")

QUICK = dict(runs=400, seed=1)


def clinics(rng, k=20, m=8, spread=0.8, effect=0.0):
    """k clinics with m patients each; treatment is given to whole clinics."""
    site = np.repeat(np.arange(k), m)
    y = 20 + rng.normal(size=k * m) + spread * rng.normal(size=k)[site] + effect * (site % 2)
    return pd.DataFrame({"y": y, "site": site, "treat": np.where(site % 2, "b", "a")})


def split(d, y=None):
    y = d["y"] if y is None else y
    return np.asarray(y[d["treat"] == "b"], float), np.asarray(y[d["treat"] == "a"], float)


def welch(b, a):
    r = st.ttest_ind(b, a, equal_var=False)
    e = b.mean() - a.mean()
    se = math.sqrt(b.var(ddof=1) / len(b) + a.var(ddof=1) / len(a))
    h = se * st.t.ppf(0.975, 2 * len(a) - 2 if len(a) == len(b) else len(a) + len(b) - 2)
    return e, e - h, e + h, r


def rows(d):
    return welch(*split(d))[:3]


def means(d):
    return rows(d.groupby(["site", "treat"], as_index=False).y.mean())


# ----------------------------------------------------------------- finding the interval
def test_an_interval_is_found_in_what_people_return():
    three = (1.5, 1.0, 2.0)
    Trend = namedtuple("Trend", "trend p slope lower_ci upper_ci")
    for res in [three, [1, 1.5, 2], (1.5, 2, 1), (2, 1.5, 1), (1.5, (1, 2)), np.array([1.5, 1, 2]), {"slope": 1.5, "ci_low": 1, "ci_high": 2, "p": 0.3},
                {"estimate": 1.5, "ci": (1, 2)}, Trend("up", 0.01, 1.5, 1.0, 2.0), pd.Series({"est": 1.5, "lwr": 1, "upr": 2})]:
        assert extract_interval(res) == pytest.approx(three)
    for res in [(1, 2), (2, 1), (float("nan"), 1, 2), pd.Series([1.0, 2.0])]:
        e, lo, hi = extract_interval(res)
        assert math.isnan(e) and (lo, hi) == (1, 2)
    d = clinics(np.random.default_rng(0))
    r = st.ttest_ind(*split(d))
    assert extract_interval(r)[1:] == pytest.approx(tuple(r.confidence_interval()))
    assert extract_interval(r, level=0.9)[1:] == pytest.approx(tuple(r.confidence_interval(0.9)))
    s = st.theilslopes(d.y, d.site)
    assert extract_interval(s) == pytest.approx((s.slope, s.low_slope, s.high_slope))


@pytest.mark.parametrize("res, words", [
    (3.0, "no interval"), ("text", "no interval"), ((1, 2, 3, 4), "not an interval"), ((1, 3, 2), "not an interval"), (st.linregress([1, 2, 3], [1, 3, 2]), "no interval"),
    ({"a_low": 1, "a_high": 2, "b_low": 1, "b_high": 3}, "several intervals"),
])
def test_an_interval_is_never_guessed(res, words):
    with pytest.raises(NoInterval, match=words):
        extract_interval(res)


def test_the_right_row_of_a_fitted_model_is_read():
    smf = pytest.importorskip("statsmodels.formula.api")
    d = clinics(np.random.default_rng(0)).assign(age=lambda d: d.site % 7)
    fit = smf.ols("y ~ treat + age", d).fit()
    want = (fit.params["treat[T.b]"], *fit.conf_int().loc["treat[T.b]"])
    assert extract_interval(fit, ["treat"]) == pytest.approx(want)
    assert extract_interval(fit.conf_int(), ["treat"])[1:] == pytest.approx(want[1:])
    with pytest.raises(NoInterval, match="several intervals"):
        extract_interval(fit)


# ----------------------------------------------------------------- what it measures
def on_logs(d):
    return np.array(welch(*split(d, np.log(d["y"])))[:3])


def logit(d):
    b, a = split(d)
    t = np.array([[np.sum(a == 0), np.sum(a == 1)], [np.sum(b == 0), np.sum(b == 1)]]) + 0.5
    e, h = math.log(t[1, 1] * t[0, 0] / t[1, 0] / t[0, 1]), 1.96 * math.sqrt((1 / t).sum())
    return np.array([e, e - h, e + h])


def dated(d, x):
    r = st.linregress(x, d["y"])
    h = 2 * r.stderr
    return r.slope, r.slope - h, r.slope + h


@pytest.mark.parametrize("name, f, column, kind, measure, unit, per", [
    ("difference", rows, "treat", "add", "difference", 1, ""),
    ("other way round", lambda d: [-v for v in rows(d)], "treat", "add", "difference", -1, ""),
    ("ratio", lambda d: np.exp(on_logs(d)), "treat", "multiply", "ratio", 1, ""),
    ("percent", lambda d: 100 * np.expm1(on_logs(d)), "treat", "multiply", "percent", 1, ""),
    ("log10", lambda d: on_logs(d) / math.log(10), "treat", "multiply", "log ratio", 1 / math.log(10), "log10"),
    ("per year", lambda d: dated(d, d["when"].dt.year + (d["when"].dt.dayofyear - 1) / 365.25), "when", "add", "difference", None, "per year"),
    ("per day", lambda d: dated(d, (d["when"] - pd.Timestamp("2000-01-01")).dt.days), "when", "add", "difference", None, "per day"),
    ("log odds", logit, "treat", "odds", "log odds ratio", 1, ""),
    ("odds ratio", lambda d: np.exp(logit(d)), "treat", "odds", "odds ratio", 1, ""),
])
def test_it_works_out_what_the_interval_measures(name, f, column, kind, measure, unit, per):
    rng = np.random.default_rng(2)
    d = clinics(rng, k=60, m=3, spread=0).assign(when=pd.date_range("2005-01-10", periods=180, freq="40D"))
    if kind == "odds":
        d["y"] = (rng.random(len(d)) < 0.4).astype(int)
    m = sc.check_interval(f, d, column, outcome="y", runs=200, workers=1).results[0].meaning
    assert (m.kind, m.measure, m.per, m.sure) == (kind, measure, per, True)
    if unit is None:
        unit = {"per year": 365.25, "per day": 1}[per] / (179 * 40)
    assert m.unit == pytest.approx(unit, rel=0.01) and m.exact == (kind != "odds")


def test_an_interval_for_something_else_is_refused():
    d = clinics(np.random.default_rng(0))

    def average(d):
        y = split(d)[0]
        return y.mean() - 0.3, y.mean() + 0.3
    with pytest.raises(ValueError, match="does not look like an interval for the effect of 'treat'"):
        sc.check_interval(average, d, "treat", outcome="y", **QUICK)


def test_a_correlation_is_checked_with_nothing_to_find_only():
    d = clinics(np.random.default_rng(0)).assign(dose=np.random.default_rng(1).normal(size=160))
    r = sc.check_interval(lambda d: st.pearsonr(d.dose, d.y), d, "dose", outcome="y", **QUICK)
    assert r.results[0].meaning is None and r.results[0].status == "sound" and r.results[0].fair is None
    assert "correlation" in str(r)


# ----------------------------------------------------------------- the verdict
def test_rows_are_too_narrow_and_clinic_means_are_not():
    d = clinics(np.random.default_rng(3), spread=1.0, effect=0.5)
    r = sc.check_interval({"rows": rows, "means": means}, d, "treat", "site", outcome="y", **QUICK)
    a, b = r["rows"], r["means"]
    assert a.status == "misses" and a.contains < 0.8 and b.status == "sound" and 0.92 < b.contains < 0.98
    assert r.sound == ["means"] and r.best == "means" and not r.ok
    assert 1.4 < a.stretch < 3 and 0.8 < b.stretch < 1.25
    assert a.fair == pytest.approx(b.fair, abs=0.35)  # a fair interval hardly depends on the analysis
    assert b.fair == pytest.approx(b.reported[1:], abs=0.25)
    text = str(r)
    assert "1 of 2 intervals is sound" in text and "too narrow" in text and "difference in y, treat 'b' against treat 'a'" in text
    json.dumps(r.to_dict())


def test_missed_blocks_are_noticed():
    d = clinics(np.random.default_rng(3), spread=1.0)
    r = sc.check_interval(rows, d, "treat", outcome="y", **QUICK)
    assert [g.by for g in r.groupings] == ["site"] and not r.ok and "keep_together='site'" in str(r)


def test_estimates_that_shrink_or_vanish_are_caught():
    d = clinics(np.random.default_rng(4), k=60, m=2, spread=0)

    def shrunk(d):
        e, lo, hi = rows(d)
        return 0.6 * e, 0.6 * e - (hi - e), 0.6 * e + (hi - e)

    def only_if_significant(d):
        e, lo, hi = rows(d)
        return (0.0, lo - e, hi - e) if lo < 0 < hi else (e, lo, hi)
    r = sc.check_interval({"shrunk": shrunk, "only": only_if_significant}, d, "treat", outcome="y", measures="difference", **QUICK)
    assert r["shrunk"].status == "misses" and r["shrunk"].finds == pytest.approx(0.6, abs=0.05) and r["shrunk"].rate < 0.05
    assert r["only"].status == "misses" and r["only"].finds is None
    assert "shows only" in str(r)
    asks = sc.check_interval(shrunk, d, "treat", outcome="y", **QUICK)  # it could also be a unit of its own
    assert not asks.results[0].meaning.sure and "what does the interval measure" in str(asks)


def test_half_the_detection_limit_flattens_a_trend():
    """With half of all logarithms below the limit, 0.5 + 0.4 * log(2) = 78% of a small change is left, give or take 7% from table to table."""
    rng = np.random.default_rng(5)
    year = np.repeat(np.arange(2000, 2016), 12)
    d = pd.DataFrame({"year": year, "value": ["<1" if x < 1 else f"{x:.3f}" for x in np.exp(rng.normal(size=192))]})

    def slope(d):
        r = st.linregress(d.year, np.log(d.value.str.replace("<1", "0.5").astype(float)))
        return r.slope, r.slope - 2 * r.stderr, r.slope + 2 * r.stderr
    r = sc.check_interval(slope, d, "year", outcome="value", **QUICK)
    x = r.results[0]
    assert x.meaning.per == "per year" and not x.meaning.exact and len(x.planted) == 4
    assert 0.6 < x.finds < 0.9 and "results such as <1" in " ".join(str(r).split())


def test_an_interval_from_zero_to_zero_is_not_sound():
    """With most results below the limit the median slope is exactly 0, and so are both ends: right only if nothing changes."""
    rng = np.random.default_rng(1)
    year = np.repeat(np.arange(2000, 2016), 6)
    d = pd.DataFrame({"year": year, "value": ["<1" if x < 1 else f"{x:.2f}" for x in np.exp(rng.normal(size=96) - 0.6)]})
    r = sc.check_interval(lambda d: st.theilslopes(d.value.str.replace("<1", "0.5").astype(float), d.year), d, "year", outcome="value", **QUICK)
    x = r.results[0]
    assert x.reported == (0, 0, 0) and 1 - x.rate > 0.95 and x.status == "misses" and x.contains < 0.5


def test_a_needlessly_wide_interval_is_named():
    d = clinics(np.random.default_rng(6), spread=0)

    def wide(d):
        e, lo, hi = rows(d)
        return e, e - 2 * (e - lo), e + 2 * (hi - e)
    r = sc.check_interval(wide, d, "treat", "site", outcome="y", **QUICK)
    assert r.results[0].wide and "wider than it needs to be" in str(r)
    assert np.ptp(r.results[0].fair) < 0.75 * np.ptp(r.results[0].reported[1:])


# ----------------------------------------------------------------- the fair interval
@pytest.mark.parametrize("as_dict", [False, True])
def test_the_fair_interval_holds_for_any_analysis(as_dict):
    """Whether the true change lies inside takes one step: shuffle the table with that change taken out, and put it back in."""
    def nonsense(d):  # the width has nothing to do with the data
        b, a = split(d)
        return b.mean() - a.mean() - 0.2, b.mean() - a.mean() + 0.2
    m, runs = I.Meaning("add", "difference", 1.0), 99
    held = {rows: 0, nonsense: 0}
    for i in range(60):
        d = clinics(np.random.default_rng([7, i]), k=12, m=5, effect=1.0)
        d = {k: np.asarray(v) for k, v in d.items()} if as_dict else d
        s = T.Scramble(d, ["treat"], *T.block_codes(d, "site"), None, "y")
        change = I.Change(d, "y", s, "add")
        for f in held:
            without, back, got = I._Without(d, change, 0.0), I._fixed(change, 1.0), []
            for j in range(runs):
                rng = np.random.default_rng([i, j])
                got.append(I._ci(lambda d, f=f: extract_interval(f(d)), back(s.draw(rng, without.table(1.0, rng)), 1, rng))[0])
            need = np.sort(I._stretch(np.array(got), m, 1.0))[94]
            held[f] += I._stretch(np.array(extract_interval(f(d))), m, 1.0) <= need
    assert all(51 <= n <= 60 for n in held.values()), held  # 57 expected


def test_taking_a_change_out_and_putting_it_back_changes_nothing():
    d = clinics(np.random.default_rng(8))
    for table in (d, {k: np.asarray(v) for k, v in d.items()}):
        s = T.Scramble(table, ["treat"], *T.block_codes(table, "site"), None, "y")
        change, rng = I.Change(table, "y", s, "add"), np.random.default_rng(0)
        out = change(I._Without(table, change, 0.0).table(3.0, rng), 3.0, rng)
        assert list(out) == list(table) and np.allclose(np.asarray(out["y"]), d.y)
        flat = I._Without(table, change, 0.0).table(3.0, rng)[I._HIDDEN]
        assert np.asarray(flat)[d.treat == "b"].mean() - np.asarray(flat)[d.treat == "a"].mean() == pytest.approx(rows(d)[0] - 3)


def test_a_change_leaves_as_many_results_below_the_limit():
    rng = np.random.default_rng(9)
    year = np.repeat(np.arange(2000, 2020), 10)
    even = rng.normal(size=200) + 0.1 * (year - 2000)
    for kind, v in (("add", 4 + even), ("multiply", np.exp(even))):
        limit = np.round(np.quantile(v, 0.3), 1)
        d = pd.DataFrame({"year": year, "value": [f"<{limit}" if x < limit else f"{x:.3f}" for x in v]})
        s = T.Scramble(d, ["year"], *T.block_codes(d, "year"), None, "value")
        flat = I.Change(d, "value", s, kind).flat(d, s, rng)
        assert abs(flat.value.str.startswith("<").mean() - d.value.str.startswith("<").mean()) < 0.17  # a trend spreads them more
        assert abs(st.kendalltau(flat.year, flat.value.str.replace("<", "").astype(float))[0]) < 0.08


@pytest.mark.parametrize("k", [4, 6])
def test_too_few_blocks_give_no_fair_interval(k):
    """Three clinics against three can be arranged in 20 ways, and each has a mirror image: nothing can be odd enough."""
    d = clinics(np.random.default_rng(10), k=k, m=10, effect=9)
    r = sc.check_interval({"rows": rows, "means": means}, d, "treat", "site", outcome="y", **QUICK)
    assert [x.fair for x in r.results] == [None, None] and "with too few blocks to shuffle" in " ".join(str(r).split())


def test_the_level_counts():
    d = clinics(np.random.default_rng(11), spread=0)
    r = sc.check_interval(lambda d: st.ttest_ind(*split(d)), d, "treat", outcome="y", level=0.8, runs=600, seed=1)
    assert r.results[0].status == "sound" and 0.74 < r.results[0].contains < 0.86 and "80% is right" in " ".join(str(r).split())


@pytest.mark.parametrize("more, words", [
    (dict(measures="size"), "measures must be one of"), (dict(measures="odds ratio"), "does not suit"), (dict(level=95), "level is"),
    (dict(outcome="z"), "no column called"),
])
def test_mistakes_get_a_clear_answer(more, words):
    d = clinics(np.random.default_rng(0))
    with pytest.raises(ValueError, match=words):
        sc.check_interval(rows, d, "treat", **{"outcome": "y", **QUICK, **more})


def test_other_mistakes_get_a_clear_answer():
    d = clinics(np.random.default_rng(0))
    with pytest.raises(ValueError, match="gives no interval"):
        sc.check_interval(lambda d: 0.3, d, "treat", outcome="y", **QUICK)
    with pytest.raises(ValueError, match="one table at a time"):
        sc.check_interval(rows, {"a": d, "b": d}, "treat", outcome="y", **QUICK)
    with pytest.raises(ValueError, match="categories"):
        sc.check_interval(lambda d: (0.0, 1.0), d.assign(y=np.tile(["x", "y", "z", "x"], 40)), "treat", outcome="y", **QUICK)


def test_the_same_seed_gives_the_same_report_on_any_number_of_cores():
    d = clinics(np.random.default_rng(12))
    a, b = (sc.check_interval(rows, d, "treat", "site", outcome="y", runs=200, seed=3, workers=w).to_dict() for w in (1, 2))
    a.pop("seconds"), b.pop("seconds")
    assert json.dumps(a) == json.dumps(b)
    assert isinstance(sc.check_interval(rows, d, "treat", "site", runs=200, workers=1).results[0], A.Judged)
