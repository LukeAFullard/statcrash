"""Whole-analysis checks: scrambling, missed grouping, planted changes, and the traps found while building it."""
import itertools
import json
import subprocess
import sys

import numpy as np
import pytest

import statcrash as sc
from statcrash import analysis as A
from statcrash import outcome as O
from statcrash import table as T

pd = pytest.importorskip("pandas")
st = pytest.importorskip("scipy.stats")


def sites(rng, k=20, m=10, spread=0.8, effect=0.0):
    """k sites with m samples each; treatment is given to whole sites."""
    site = np.repeat(np.arange(k), m)
    y = np.exp(rng.normal(size=k * m) + spread * rng.normal(size=k)[site] + effect * (site % 2))
    return pd.DataFrame({"y": y, "site": site, "treat": np.where(site % 2, "b", "a")})


def rows(d):
    return st.mannwhitneyu(d.y[d.treat == "b"], d.y[d.treat == "a"]).pvalue


def means(d):
    m = np.log(d.y).groupby(d.site).mean()
    t = d.treat.groupby(d.site).first()
    return st.ttest_ind(m[t == "b"], m[t == "a"]).pvalue


def scramble(d, col, keep=None, within=None, outcome="y"):
    blocks, words = T.block_codes(d, keep)
    strata = None if within is None else T.block_codes(d, within)[0]
    return T.Scramble(d, [col], blocks, words, strata, outcome)


def monthly(n=120):
    date = pd.date_range("2004-01-29", periods=n, freq="30D")
    return pd.DataFrame({"date": date, "y": np.arange(n, dtype=float), "yr": date.year, "month": date.month,
                         "dec": date.year + (date.day_of_year - 1) / 365.25})


# ----------------------------------------------------------------- scrambling
def test_blocks_move_whole_and_recodings_follow():
    d = sites(np.random.default_rng(0)).assign(code=lambda d: d.site % 2)
    s = scramble(d, "treat", "site")
    out = s.draw(np.random.default_rng(1))
    assert s.kind == "labels" and s.also == ["code"]
    assert out.groupby("site").treat.nunique().max() == 1
    assert ((out.treat == "b") == (out.code == 1)).all()
    assert (out.treat != d.treat).any() and (out.y == d.y).all() and (out.site == d.site).all()


def test_whole_years_change_places_and_every_time_column_follows():
    d = monthly()
    s = scramble(d, "date", "year")
    out = s.draw(np.random.default_rng(1))
    assert s.kind == "calendar" and set(s.also) == {"yr", "dec"}
    assert out.date.is_monotonic_increasing                  # still in time order, as the analysis may expect
    assert (out.yr == out.date.dt.year).all() and (np.floor(out.dec) == out.yr).all()
    assert (out.month == out.date.dt.month).all()            # 29 February must not become 1 March

    def years(t):
        return sorted(tuple(sorted(v)) for _, v in t.groupby(t.date.dt.year).y)
    assert years(out) == years(d) and not (out.y == d.y).all()


def test_a_decimal_year_keeps_its_fraction():
    d = monthly().drop(columns="date")
    out = scramble(d, "yr", "yr").draw(np.random.default_rng(1))
    assert out.dec.nunique() == d.dec.nunique() and (np.floor(out.dec) == out.yr).all()


def test_groups_inside_blocks_swap_names_or_stay_inside():
    d = sites(np.random.default_rng(0)).assign(treat=np.tile(["a", "b"], 100))
    s = scramble(d, "treat", "site")
    changed = (s.draw(np.random.default_rng(1)).treat != d.treat).groupby(d.site).mean()
    assert s.kind == "swap" and set(changed) == {0.0, 1.0}
    inside = scramble(d, "treat", None, "site").draw(np.random.default_rng(1))
    assert (inside.groupby(["site", "treat"]).size() == 5).all()


@pytest.mark.parametrize("kind", ["tz", "Int64", "bool", "category"])
def test_column_types_survive(kind):
    rng = np.random.default_rng(0)
    d = sites(rng)
    col, keep = "treat", "site"
    if kind == "tz":
        d, col, keep = monthly(), "date", "year"
        d["date"] = d.date.dt.tz_localize("Pacific/Auckland")
    elif kind == "Int64":
        d["y"] = pd.array([None, *range(1, len(d))], dtype="Int64")
    elif kind == "bool":
        d["y"] = d.y > 1
    else:
        d["treat"] = d.treat.astype("category")
    s = scramble(d, col, keep)
    out = s.draw(rng)
    assert out[col].dtype == d[col].dtype and out.y.dtype == d.y.dtype
    planted = O.Plant(d, "y", s)(out, 0.5, rng)
    assert len(planted) == len(d) and (kind != "bool" or planted.y.dtype == bool)


def test_a_period_that_starts_mid_year_is_reported():
    d = monthly().assign(treat=lambda d: np.where(d.date < "2009-06-01", "before", "after"))
    s = scramble(d, "treat", "year")
    assert s.kind == "labels" and "rows differ" in s.describe()


def test_nothing_to_scramble():
    d = sites(np.random.default_rng(0))
    with pytest.raises(ValueError, match="nothing to scramble"):
        scramble(d.assign(treat="a"), "treat", "site")


# ----------------------------------------------------------------- the effect in the table, and planted ones
def test_the_tables_own_effect_is_taken_out():
    rng = np.random.default_rng(0)
    d = sites(rng, spread=0, effect=1.0)
    s = scramble(d, "treat", "site")
    assert rows(d) < 1e-6 and rows(O.Plant(d, "y", s).without_effect(d, s, rng)) > 0.9
    b = d.assign(y=(d.y > 2).astype(float))
    flat = O.Plant(b, "y", s).without_effect(b, s, rng)
    share = flat.groupby("treat").y.mean()
    assert abs(share["a"] - share["b"]) < 0.12 < abs(b.groupby("treat").y.mean().diff().iloc[-1])


def test_non_detects_stay_at_the_limit():
    rng = np.random.default_rng(0)
    d = sites(rng)
    d["y"] = np.maximum(d.y, 0.8)
    s = scramble(d, "treat", "site")
    p = O.Plant(d, "y", s)
    out = s.draw(rng)
    for size in (2.0, -2.0):
        new = p(out, size, rng)
        assert (new.y[out.y == 0.8] == 0.8).all() and new.y.min() == 0.8


def test_changes_are_planted_in_the_later_group():
    d = sites(np.random.default_rng(0)).replace({"a": "before", "b": "after"})
    assert O.Plant(d, "y", scramble(d, "treat", "site")).target == "after"


def test_smallest_change_matches_the_textbook():
    """Two groups of 50, t-test: 0.57 standard deviations are found 80% of the time."""
    rng = np.random.default_rng(3)
    d = {"y": rng.normal(10, 1, 100), "g": np.repeat(["a", "b"], 50)}

    def t(d):
        return st.ttest_ind(d["y"][d["g"] == "a"], d["y"][d["g"] == "b"]).pvalue
    r = sc.check_analysis(t, d, "g", runs=1500, seed=1)
    assert r.plant.kind == "add" and r.results[0].status == "sound"
    assert 0.48 < abs(r.results[0].detects) < 0.66


# ----------------------------------------------------------------- the verdicts
def test_rows_treated_as_separate_evidence_are_caught():
    d = sites(np.random.default_rng(1))
    r = sc.check_analysis({"rows": rows, "means": means}, d, "treat", "site", runs=600)
    assert r["rows"].status == "false alarms" and r["rows"].rate > 0.2
    assert r.sound == ["means"] == [r.best] and not r.ok
    assert r["rows"].interval[0] < r["rows"].rate < r["rows"].interval[1]
    assert "NOT SOUND" in r.text() and "Use 'means'" in r.text()
    assert r.text().startswith("RESULT: 1 of 2 analyses is sound on this table: 'means'")


def test_missing_blocks_are_noticed():
    d = sites(np.random.default_rng(1))
    r = sc.check_analysis(rows, d, "treat", runs=400, sensitivity=False)
    assert [g.by for g in r.groupings] == ["site"]
    assert not r.ok and r.sound == [] and r.best is None
    assert "keep_together='site'" in r.text() and "not settled" in r.text().splitlines()[0]


def test_missing_years_are_noticed_from_dates():
    rng = np.random.default_rng(0)
    d = monthly(240)
    d["y"] = np.exp(rng.normal(size=240) + rng.normal(size=40)[d.yr - 2004])

    def trend(d):
        return st.kendalltau(d.date.astype("int64"), d.y).pvalue
    r = sc.check_analysis(trend, d[["date", "y"]], "date", runs=400, sensitivity=False)
    assert "year" in [g.by for g in r.groupings]


def test_a_design_that_shares_labels_is_mentioned_even_when_sites_look_alike():
    d = sites(np.random.default_rng(2), spread=0)
    r = sc.check_analysis(rows, d, "treat", runs=300, sensitivity=False)
    assert not r.groupings and r.nested == ["site"]
    assert "Check first" in r.text() and "only if" in r.text().splitlines()[0]


def test_a_real_effect_does_not_get_a_sound_analysis_accused():
    d = sites(np.random.default_rng(4), spread=0.3, effect=2.0)
    r = sc.check_analysis(means, d, "treat", "site", runs=600, sensitivity=False)
    assert r.results[0].status == "sound" and r.results[0].fair < 0.01


def test_few_blocks_are_unclear_not_sound():
    """Eight sites that happen to look alike cannot show that rows are separate evidence."""
    d = sites(np.random.default_rng(5), k=8, m=12, spread=0)
    r = sc.check_analysis(rows, d, "treat", "site", runs=400, sensitivity=False).results[0]
    assert r.status == "unclear" and r.interval[1] > 0.15


def test_the_range_for_block_differences_holds_the_truth():
    rng, hit = np.random.default_rng(0), 0
    for _ in range(60):
        d = sites(rng, k=14, m=8, spread=0.5)
        s = scramble(d, "treat", "site")
        p = O.Plant(d, "y", s)
        lo, hi = O.Shake(p.without_effect(d, s, rng), p, s, rng, B=200).span
        hit += lo <= 0.5 <= hi
    assert hit >= 48                                         # 90% expected; 48 of 60 has a chance of about 1 in 70


def test_picking_the_best_of_many_is_caught():
    d = sites(np.random.default_rng(6), spread=0).drop(columns="site")
    d["month"] = np.tile(np.arange(1, 11), 20)

    def pick(d):
        return min([rows(d)] + [rows(d[d.month == m]) for m in range(1, 7)])
    assert sc.check_analysis(pick, d, "treat", outcome="y", runs=300, sensitivity=False).results[0].status == "false alarms"


# ----------------------------------------------------------------- awkward analyses
def test_an_analysis_cannot_damage_the_table():
    d = sites(np.random.default_rng(1))
    before = d.copy()

    def rude(d):
        p = rows(d)
        d["y"] = 0.0
        d.drop(index=d.index[:50], inplace=True)
        return p
    r = sc.check_analysis({"rude": rude, "polite": rows}, d, "treat", "site", outcome="y", runs=100, sensitivity=False)
    assert d.equals(before) and r["rude"].rate == r["polite"].rate


def test_failures_are_counted_and_explained():
    d = sites(np.random.default_rng(1))

    def picky(d):
        if d.treat.iloc[0] == "b":
            raise RuntimeError("no baseline")
        return means(d)
    r = sc.check_analysis(picky, d, "treat", "site", outcome="y", runs=200, sensitivity=False)
    assert 0.3 < r.results[0].tally.failed / 200 < 0.7 and "no baseline" in r.text()


def test_an_analysis_that_ignores_the_column_is_refused():
    d = sites(np.random.default_rng(1))
    with pytest.raises(ValueError, match="never changed the answer"):
        sc.check_analysis(lambda _: rows(d), d, "treat", "site", outcome="y")
    dated = monthly(48).assign(period=lambda d: np.where(d.yr < 2006, "x", "y"))
    with pytest.raises(ValueError, match="never changed the answer"):
        sc.check_analysis(lambda d: st.mannwhitneyu(d.y[d.yr < 2006], d.y[d.yr >= 2006]), dated, "period", outcome="y")


def test_helpful_errors():
    d = sites(np.random.default_rng(1))
    two = d.assign(z=d.y * 2)
    for table, args, words in ((d, ("treatment",), "no column called"), (d, ("treat", "river"), "keep_together|river"),
                               (d.assign(treat=d.treat.where(d.site > 0)), ("treat",), "missing values"),
                               (d.set_index("treat"), ("treat",), "reset_index"),
                               (two, ("treat",), "outcome=")):
        with pytest.raises(ValueError, match=words):
            sc.check_analysis(lambda t: rows(t.assign(y=t.y + t.get("z", 0))), table, *args)


def test_few_arrangements_are_pointed_out():
    d = sites(np.random.default_rng(1), k=6)
    r = sc.check_analysis(means, d, "treat", "site", runs=100, sensitivity=False)
    assert "only 20 arrangements" in r.text() and "0.05" in r.text()


def test_same_answer_whatever_the_workers_and_plain_json():
    d = sites(np.random.default_rng(1), k=10)
    a, b = (sc.check_analysis({"r": rows, "m": means}, d, "treat", "site", runs=100, workers=w).to_dict() for w in (1, 2))
    a.pop("seconds"), b.pop("seconds")
    assert json.dumps(a, default=float) == json.dumps(b, default=float)


def test_repaired_analysis_matches_every_arrangement_counted():
    d = sites(np.random.default_rng(8), k=8, m=6)
    p0, seen = rows(d), []
    for pick in itertools.combinations(range(8), 4):
        seen.append(rows(d.assign(treat=np.where(d.site.isin(pick), "b", "a"))) <= p0 * (1 + 1e-9))
    fair = sc.repair_analysis(rows, "treat", "site", B=1500)
    assert abs(fair(d) - np.mean(seen)) < 0.05


def test_pandas_is_not_needed():
    code = ("import sys, numpy as np, statcrash as sc; rng = np.random.default_rng(0); s = np.repeat(np.arange(12), 6);"
            "d = {'y': rng.normal(size=72), 'site': s, 'g': np.where(s % 2, 'b', 'a')};"
            "f = lambda d: float(np.exp(-9 * abs(d['y'][d['g'] == 'a'].mean() - d['y'][d['g'] == 'b'].mean())));"
            "r = sc.check_analysis(f, d, 'g', 'site', runs=100, workers=1); print(r);"
            "assert not {'pandas', 'scipy'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_alike_is_calibrated():
    rng = np.random.default_rng(0)
    cell = np.repeat(np.arange(12), 6)
    p = [A._alike(rng.normal(size=72), cell, np.zeros(72, int), rng) for _ in range(80)]
    assert np.mean(np.array(p) <= 0.05) <= 0.14


def test_it_says_what_it_looked_at_when_the_table_cannot_tell():
    rng = np.random.default_rng(0)
    d = monthly().assign(y=rng.normal(10, 1, 120))[["date", "y"]]

    def trend(d):
        return st.kendalltau(d.date.astype("int64"), d.y).pvalue
    r = sc.check_analysis(trend, d, "date", runs=200, sensitivity=False)
    assert r.ok and "year" in r.looked_at
    assert "only if" in r.text().splitlines()[0] and "keep_together='year'" in r.text()


# ----------------------------------------------------------------- data as people write it
def test_every_way_of_writing_an_outcome_is_read_and_written_back():
    for values, form, numbers in (
        (["yes", "no", "yes", "no"], "pair", [1, 0, 1, 0]),
        (["died", "survived", "died", "survived"], "pair", [1, 0, 1, 0]),
        (["low", "mid", "high", "mid", "low", "high", "mid", "low", "low"], "groups", [1, 2, 0, 2, 1, 0, 2, 1, 1]),
        (["1.5", "2", "3.25", "2"], "text", [1.5, 2, 3.25, 2]),
        ([True, False, None, True], "pair", [1, 0, np.nan, 1]),
        ([3.5, "<0.01", 0.2, ">900"], "text", [3.5, 0.01, 0.2, 900]),
    ):
        for data in (pd.DataFrame({"y": values}), {"y": np.array(values, dtype=object)}):
            o = O.Outcome(data, "y")
            y = o.read(data)
            assert o.form == form and np.allclose(y, numbers, rtol=1e-6, equal_nan=True)
            back = T.with_columns(data, {"y": o.write(data, y)})
            assert list(back["y"]) == list(data["y"]) or pd.isna(values).any()
            assert np.array_equal(o.read(T.with_columns(data, {"y": o.write(data, y[::-1])})), y[::-1], equal_nan=True)


def test_limits_sit_beside_the_number_they_name():
    d = pd.DataFrame({"y": ["<0.5", "0.5", "0.6", ">8", "8"]})
    a, b, _, c, e = O.Outcome(d, "y").read(d)
    assert a < b and c > e


def test_ordered_categories_keep_their_order():
    grade = pd.Categorical(["low", "high", "mid", "low"], ["low", "mid", "high"], ordered=True)
    d = pd.DataFrame({"y": grade})
    o = O.Outcome(d, "y")
    assert o.levels == ["low", "mid", "high"] and list(o.read(d)) == [0, 2, 1, 0]
    assert o.write(d, np.array([2.0, 2, 1, 0])).dtype == d.y.dtype


def test_unreadable_outcomes_are_explained():
    for values, words in ((["1.2", "3.4", "n/a", "2.2", "5", "6", "7"] * 4, "'n/a' is not one"),
                          ([f"note {i}" for i in range(30)], "30 different values"),
                          (list(pd.date_range("2020", periods=30)), "holds dates"), (["yes"] * 30, "is the same"),
                          ([1.0] * 30, "is the same")):
        d = pd.DataFrame({"y": values, "treat": np.resize(["a", "b"], len(values))})
        with pytest.raises(ValueError, match=words):
            sc.check_analysis(lambda t: 0.5, d, "treat", outcome="y")


def test_words_give_the_same_answer_as_numbers():
    d = sites(np.random.default_rng(3))
    d["y"] = (d.y > 1).astype(int)

    def chi2(t):
        return st.chi2_contingency(pd.crosstab(t.treat, t.y)).pvalue
    a = sc.check_analysis(chi2, d, "treat", "site", runs=300)
    b = sc.check_analysis(chi2, d.assign(y=np.where(d.y == 1, "yes", "no")), "treat", "site", runs=300)
    assert (a.results[0].rate, a.results[0].fair, a.results[0].interval) == (
        b.results[0].rate, b.results[0].fair, b.results[0].interval)
    assert b.outcome == "y" and b.results[0].status != "sound"


def test_categories_that_differ_between_blocks_are_caught():
    rng = np.random.default_rng(0)
    d = sites(rng, k=24, m=20)
    like = np.array([0, 1, 2])[rng.integers(0, 3, 24)][d.site]
    d["y"] = np.array(["red", "green", "blue"])[np.where(rng.random(len(d)) < 0.5, like, rng.integers(0, 3, len(d)))]

    def chi2(t):
        return st.chi2_contingency(pd.crosstab(t.treat, t.y)).pvalue
    r = sc.check_analysis(chi2, d, "treat", "site", runs=300)
    assert r.outcome == "y" and r.plant.kind == "recode" and r.results[0].status == "false alarms"
    alone = sc.check_analysis(chi2, d, "treat", runs=300, sensitivity=False)
    assert [g.by for g in alone.groupings] == ["site"]
    s, p = r.scramble, r.plant
    flat = p.without_effect(d, s, np.random.default_rng(0))
    assert chi2(flat) > 0.3 and set(flat.y) == set(d.y)
    copy = np.random.default_rng(1)
    assert (p(flat, 0.5, copy).y == p.form.levels[p.top]).mean() > (flat.y == p.form.levels[p.top]).mean() + 0.1


def test_results_below_a_limit_stay_text_and_stay_there():
    d = sites(np.random.default_rng(1))
    d["y"] = ["<0.5" if v < 0.5 else f"{v:.3g}" for v in d.y]
    seen = set()

    def mw(t):
        seen.update(type(v) for v in t.y)
        y = t.y.str.lstrip("<").astype(float)
        return st.mannwhitneyu(y[t.treat == "b"], y[t.treat == "a"]).pvalue
    r = sc.check_analysis(mw, d, "treat", "site", runs=300, workers=1)
    assert seen == {str} and r.outcome == "y" and r.results[0].status == "false alarms" and "'<0.5'" in r.text()
    more = r.plant(d, 2.0, np.random.default_rng(0))
    assert ((more.y == "<0.5") == (d.y == "<0.5")).all() and (more.y != d.y).any()


@pytest.mark.parametrize("write", ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%SZ"])
def test_dates_written_as_text(write):
    d = monthly(60)[["date", "y"]]
    text = d.assign(date=d.date.dt.strftime(write))
    assert (T.column(text, "date") == T.column(d, "date")).all()
    a, b = scramble(d, "date", "year"), scramble(text, "date", "year")
    x, y = a.draw(np.random.default_rng(3)), b.draw(np.random.default_rng(3))
    assert a.kind == b.kind == "calendar"
    assert list(x.date.dt.strftime(write)) == list(y.date) and (x.y == y.y).all()


def test_dates_that_could_be_read_two_ways_are_not_guessed():
    d = pd.DataFrame({"when": [f"0{1 + i % 9}/0{1 + i % 7}/{2000 + i // 8}" for i in range(96)], "y": np.arange(96.0)})
    with pytest.raises(ValueError, match="dayfirst"):
        sc.check_analysis(lambda t: 0.5, d, "when", "year", outcome="y")
    with pytest.raises(ValueError, match="to_datetime"):
        T.block_codes(pd.DataFrame({"y": [1.0, 2.0], "when": ["spring", "autumn"]}), "year")


def test_a_fitted_model_needs_no_picking():
    smf = pytest.importorskip("statsmodels.formula.api")
    rng = np.random.default_rng(0)
    d = sites(rng).assign(age=rng.normal(size=200))
    auto = sc.check_analysis(lambda t: smf.ols("y ~ age + treat", t).fit(), d, "treat", "site", runs=100, sensitivity=False)
    hand = sc.check_analysis(lambda t: smf.ols("y ~ age + treat", t).fit().pvalues["treat[T.b]"], d, "treat", "site",
                             outcome="y", runs=100, sensitivity=False)
    assert auto.outcome == "y" and auto.results[0].rate == hand.results[0].rate


def test_which_column_was_measured_is_not_guessed_from_a_covariate():
    d = sites(np.random.default_rng(0)).assign(y=lambda t: np.where(t.y > 1, "yes", "no"), dose=lambda t: np.arange(200) % 7)

    def test(t):
        return st.chi2_contingency(pd.crosstab(t.treat, t.y + (t.dose > 3).astype(str))).pvalue
    with pytest.raises(ValueError, match="which column is the outcome.*y, dose|which column is the outcome.*dose, y"):
        sc.check_analysis(test, d, "treat", "site")


def test_gaps_in_the_outcome_do_not_shift_the_rest():
    rng = np.random.default_rng(0)
    d = sites(rng, k=30, m=40)
    for y in (np.where(d.y > 1, 1.0, 0.0), np.array(["x", "y", "z"], dtype=object)[np.arange(1200) % 3]):
        full = d.assign(y=y)
        gaps = full.assign(y=full.y.where(rng.random(1200) > 0.4))
        s = scramble(gaps, "treat", "site")
        p = O.Plant(gaps, "y", s)
        new = O.Shake(gaps, p, s, rng, B=100).table(0.0, rng)
        assert (new.y.isna() == gaps.y.isna()).all()
        assert abs(np.nanmean(p.form.read(new) == 0) - np.nanmean(p.form.read(gaps) == 0)) < 0.05


def test_an_analysis_that_fails_is_reported_as_such():
    d = sites(np.random.default_rng(0))
    with pytest.raises(ValueError, match="no p-value for the table as it is: ZeroDivisionError"):
        sc.check_analysis(lambda t: 1 / 0, d, "treat", "site")


def test_taking_out_the_effect_leaves_blocks_as_different_as_they_were():
    """Over many null tables, the average false-alarm rate has to be the true one."""
    rng, said, true = np.random.default_rng(0), [], []
    for _ in range(150):
        d = {k: v.to_numpy() for k, v in sites(rng, k=8, m=6, spread=0.6).items()}

        def t(d):
            b, y = d["treat"] == "b", np.log(d["y"])
            return abs(y[b].mean() - y[~b].mean()) / np.sqrt((y[b].var(ddof=1) + y[~b].var(ddof=1)) / 24) > 2.013
        true.append(t(d))
        s = scramble(d, "treat", "site")
        null = O.Plant(d, "y", s).nothing_to_find(d, s, rng)
        said.append(np.mean([t(s.draw(rng, null)) for _ in range(40)]))
    truth = np.mean([t({k: v.to_numpy() for k, v in sites(rng, k=8, m=6, spread=0.6).items()}) for _ in range(1500)])
    assert abs(np.mean(said) - truth) < 0.05


def test_values_below_the_limit_get_likely_places():
    rng = np.random.default_rng(0)
    true = np.exp(rng.normal(size=4000))
    d = pd.DataFrame({"y": ["<0.8" if v < 0.8 else f"{v:.4g}" for v in true], "site": np.arange(4000) // 10,
                      "treat": np.where(np.arange(4000) // 10 % 2, "a", "b")})
    p = O.Plant(d, "y", scramble(d, "treat", "site"), "multiply")
    level = p.levels_of(p.form.read(d), np.ones(4000, bool), rng)
    low = np.log(true) < np.log(0.8)
    assert abs(level[low].mean() - np.log(true)[low].mean()) < 0.08 and abs(level.std() - 1) < 0.05
    assert level[low].max() <= np.log(0.8) and np.allclose(level[~low], np.log(true)[~low], atol=1e-3)


# ----------------------------------------------------------------- the report
def test_the_report_starts_with_the_answer_and_then_says_what_to_do():
    d = sites(np.random.default_rng(1))
    r = sc.check_analysis(rows, d, "treat", "site", runs=400, sensitivity=False)
    lines = r.text().splitlines()
    assert lines[0].startswith("RESULT: NOT SOUND") and lines.index("WHAT TO DO") < 8
    assert "Report its fair p-value" in r.text() and "reduce each site to one value" in " ".join(r.text().split())
    assert r.to_dict()["advice"] and max(map(len, lines)) <= 125


def test_visits_belong_to_the_patient_first():
    """Age is the same at every visit, and patients share clinics. The question to ask first is about patients."""
    rng = np.random.default_rng(3)
    k, n = 36, 5
    who = np.repeat(np.arange(k), n)
    d = pd.DataFrame({"age": rng.integers(20, 32, k)[who], "weight": (50.3 + 1.1 * rng.permutation(k))[who], "clinic": who // 3,
                      "patient": [f"P{i}" for i in who], "treat": np.where(rng.permutation(np.arange(k) % 2)[who] > 0, "a", "b")})
    d["y"] = np.round(rng.normal(size=k)[who] + rng.normal(size=k * n), 3)
    r = sc.check_analysis(lambda d: st.ttest_ind(d.y[d.treat == "a"], d.y[d.treat == "b"]).pvalue, d, "treat", outcome="y", runs=300,
                          sensitivity=False)
    assert [g.by for g in r.groupings][:1] == ["patient"] and "keep_together='patient'" in r.text()
    assert "age" not in [g.by for g in r.groupings] and "weight" not in r.looked_at


def test_the_whole_school_is_asked_about_when_only_it_matters():
    rng = np.random.default_rng(1)
    school, room = np.repeat(np.arange(24), 12), np.repeat(np.arange(72), 4)
    d = pd.DataFrame({"room": room, "school": school, "treat": np.where(rng.permutation(np.arange(24) % 2)[school] > 0, "a", "b"),
                      "y": rng.normal(size=24)[school] + rng.normal(size=288)})
    f = lambda d: st.ttest_ind(d.y[d.treat == "a"], d.y[d.treat == "b"]).pvalue  # noqa: E731
    asked = [g.by for g in sc.check_analysis(f, d, "treat", outcome="y", runs=300, sensitivity=False).groupings]
    assert asked == ["room", "school"]
    assert [g.by for g in sc.check_analysis(f, d, "treat", "room", outcome="y", runs=300, sensitivity=False).groupings] == ["school"]
