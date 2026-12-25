"""Many tables at once: the verdict over all of them, a fair answer for each, and what happens to tables that do not fit."""
import json

import numpy as np
import pytest

import statcrash as sc
from statcrash import many as M

pd = pytest.importorskip("pandas")
st = pytest.importorskip("scipy.stats")
stdtr = pytest.importorskip("scipy.special").stdtr


def clinics(rng, n=12, spread=0.8, effect=(), words=False):
    """One table for every clinic: wards, half of which had the new treatment."""
    parts = []
    for c in range(n):
        k = int(rng.integers(8, 15))
        ward = np.repeat(np.arange(k), rng.integers(5, 12, k))
        new = np.isin(np.arange(k), rng.permutation(k)[: k // 2])[ward]
        y = 10 + rng.normal(size=len(ward)) + spread * rng.normal(size=k)[ward] + 4.0 * (c in effect) * new
        parts.append(pd.DataFrame({"clinic": f"c{c}", "ward": ward, "treat": np.where(new, "new", "old"),
                                   "y": np.where(y > 10, "yes", "no") if words else y}))
    return pd.concat(parts, ignore_index=True)


def ttest(y, new):
    a, b, n = y[new], y[~new], len(y)
    s = np.sqrt((np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2)) / (n - 2) * (1 / len(a) + 1 / len(b)))
    return float(2 * stdtr(n - 2, -abs(a.mean() - b.mean()) / s)) if s > 0 else 1.0


def rows(d):
    return ttest(d.y.to_numpy(), d.treat.to_numpy() == "new")


def means(d):
    _, first, inv = np.unique(d.ward.to_numpy(), return_index=True, return_inverse=True)
    return ttest(np.bincount(inv, d.y.to_numpy()) / np.bincount(inv), d.treat.to_numpy()[first] == "new")


QUICK = dict(runs=60, sensitivity=False)


def test_the_verdict_over_all_tables_and_an_answer_for_each():
    d = clinics(np.random.default_rng(0), effect=(3, 7))
    r = sc.check_analysis({"rows": rows, "means": means}, d, "treat", "ward", by="clinic", runs=60)
    assert r["rows"].status == "false alarms" and r.sound == ["means"] == [r.main] and not r.ok
    assert {"c3", "c7"} == set(r.holds_up()) and len(r.tables) == 12 and not r.skipped
    assert r.table("c3").fair["means"] <= 0.02 and r.table("c3").allowed["means"] >= r.table("c3").fair["means"]
    text = r.text()
    assert text.startswith("RESULT: 1 of 2 analyses is sound on these 12 tables: 'means'")
    assert "2 are left: " in " ".join(text.split()) and "a rise of" in text and max(map(len, text.splitlines())) < 150
    assert len(pd.DataFrame(r.rows())) == 12 and json.dumps(r.to_dict(), default=float)


def test_many_tables_settle_what_one_table_cannot():
    d = clinics(np.random.default_rng(5), n=16, spread=0.5)
    alone = [sc.check_analysis(rows, t, "treat", "ward", **QUICK).results[0].status for _, t in list(d.groupby("clinic"))[:4]]
    assert "unclear" in alone
    assert sc.check_analysis(rows, d, "treat", "ward", by="clinic", **QUICK).results[0].status == "false alarms"


def test_a_sound_analysis_is_called_sound():
    d = clinics(np.random.default_rng(1), n=20, spread=0)
    r = sc.check_analysis({"rows": rows, "means": means}, d, "treat", "ward", by="clinic", runs=100, sensitivity=False)
    assert r["means"].status == "sound" and r["rows"].status != "false alarms" and r.holds_up() == []


def test_separate_tables_or_one_table_split_give_the_same_answer():
    d = clinics(np.random.default_rng(2), n=5)
    a = sc.check_analysis({"f": rows}, d, "treat", "ward", by="clinic", outcome="y", **QUICK).to_dict()
    b = sc.check_analysis({"f": rows}, dict(list(d.groupby("clinic", sort=False))), "treat", "ward", outcome="y", workers=1, **QUICK).to_dict()
    plain = {k: d[k].to_numpy() for k in d}
    c = sc.check_analysis({"f": lambda t: rows(pd.DataFrame(t))}, plain, "treat", "ward", by="clinic", outcome="y", **QUICK).to_dict()
    for x in (a, b, c):
        x.pop("seconds")
    assert json.dumps(a, default=float) == json.dumps(b, default=float) == json.dumps(c, default=float)
    listed = sc.check_analysis(rows, [t for _, t in d.groupby("clinic")], "treat", "ward", outcome="y", **QUICK)
    assert [t.name for t in listed.tables][:2] == ["table 1", "table 2"]


def test_missed_blocks_are_noticed_over_all_tables():
    d = clinics(np.random.default_rng(3), spread=0.6)
    r = sc.check_analysis(rows, d, "treat", by="clinic", **QUICK)
    assert [g.by for g in r.groupings] == ["ward"] and r.sound == [] and "keep_together='ward'" in r.text()
    alike = sc.check_analysis(rows, clinics(np.random.default_rng(3), spread=0), "treat", by="clinic", **QUICK)
    assert not alike.groupings and alike.nested == ["ward"] and "Check first" in alike.text()


def test_tables_that_do_not_fit_are_left_out_and_named():
    d = clinics(np.random.default_rng(4), n=4)
    odd = pd.DataFrame({"clinic": "all new", "ward": [1, 1, 2, 2], "treat": "new", "y": [1.0, 2, 3, 4]})
    flat = d[d.clinic == "c0"].assign(clinic="flat", y=1.0)
    r = sc.check_analysis(rows, pd.concat([d, odd, flat]), "treat", "ward", by="clinic", **QUICK)
    assert dict(r.skipped).keys() == {"all new", "flat"} and "2 tables were left out" in " ".join(r.text().split())
    with pytest.raises(ValueError, match="none of the 1 tables"):
        sc.check_analysis(rows, odd, "treat", "ward", by="clinic", outcome="y")
    with pytest.raises(ValueError, match="no column called 'region'"):
        sc.check_analysis(rows, d, "treat", "ward", by="region")
    with pytest.raises(ValueError, match="never changed the answer"):
        sc.check_analysis(lambda t: rows(d), d, "treat", "ward", by="clinic", outcome="y")
    with pytest.raises(ValueError, match="already a collection"):
        sc.check_analysis(rows, {"a": d}, "treat", "ward", by="clinic")


def test_words_mean_the_same_in_every_table():
    d = clinics(np.random.default_rng(6), n=10, words=True, spread=1.0)
    d.loc[d.clinic == "c1", "y"] = d.y[d.clinic == "c1"].where(d.ward % 3 > 0, "no")

    def chi2(t):
        return st.chi2_contingency(pd.crosstab(t.treat, t.y)).pvalue
    r = sc.check_analysis(chi2, d, "treat", "ward", by="clinic", **QUICK)
    assert r.outcome == "y" and r.plant.kind == "flip" and r.results[0].status == "false alarms"


def test_a_table_unlike_the_others_is_pointed_out():
    rng = np.random.default_rng(7)
    calm, wild = clinics(rng, n=24, spread=0), clinics(rng, n=1, spread=4.0).assign(clinic="wild")
    r = sc.check_analysis(rows, pd.concat([calm, wild]), "treat", "ward", by="clinic", runs=100, sensitivity=False)
    assert r.results[0].status != "false alarms"  # one table does not decide for the other 24
    if r.sound:
        assert r.odd["rows"][0] == ["wild"] and "Take care with wild" in r.text()


def test_every_row_can_carry_its_own_block_and_several_columns_can_split():
    d = clinics(np.random.default_rng(8), n=6).assign(arm=lambda t: np.where(t.clinic < "c3", "x", "y"))
    a = sc.check_analysis(rows, d, "treat", d.ward.to_numpy(), by="clinic", outcome="y", **QUICK)
    b = sc.check_analysis(rows, d, "treat", "ward", by=["arm", "clinic"], outcome="y", **QUICK)
    assert [t.fair for t in a.tables] == [t.fair for t in b.tables] and b.tables[0].name == "x / c0"


def test_allowing_for_many_tables():
    p = np.array([0.001, 0.04, 0.03, np.nan, 0.5])
    assert np.allclose(M.allowing_for_many(p), [0.004, 0.16 / 3, 0.16 / 3, np.nan, 0.5], equal_nan=True)
    if hasattr(st, "false_discovery_control"):  # scipy 1.11 or later
        assert np.allclose(M.allowing_for_many(p[[0, 1, 2, 4]]), st.false_discovery_control(p[[0, 1, 2, 4]]))
    assert M.together([0.05, 0.2, 0.01]) == pytest.approx(st.combine_pvalues([0.05, 0.2, 0.01]).pvalue)
    assert M.together([1e-3] * 400) >= 0 and M.together([1.0, 1.0]) == 1.0


def test_only_tables_near_the_line_are_shuffled_more():
    runs = np.full(20, 199.0)
    count = np.r_[np.zeros(12), 9, np.full(7, 150)]
    settled = ~M._open_yet(count, runs)
    assert settled[:12].all() and not settled[12] and settled[13:].all()
    alone = np.r_[0, np.full(19, 100)]  # 1 in 200 is not enough for one table among 20
    assert M._open_yet(alone, runs)[0] and not M._open_yet(alone * 50, runs * 50)[0]


def test_one_real_effect_among_many_tables_can_be_left():
    d = clinics(np.random.default_rng(11), n=40, spread=0.2, effect=(5,))
    r = sc.check_analysis(means, d, "treat", "ward", by="clinic", **{**QUICK, "runs": 40})
    assert r.holds_up() == ["c5"] and r.shuffles == 3999
    assert "with so few blocks, no effect is large enough" in " ".join(r.text().split())
