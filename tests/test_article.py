"""check_article: several claims, each checked against its own table, with fixed verdicts."""
import json

import pytest

import statcrash as sc
from statcrash.article import MISLEADING, NOT_CHECKABLE, UNUSUAL_NOT, WRONG

pytest.importorskip("numpy")

# 2010 to 2026: NZ road deaths (examples/nz_road_deaths.csv)
DEATHS = dict(zip(range(2010, 2027), [375, 284, 308, 253, 293, 317, 327, 377, 378, 350, 319, 319, 371, 342, 292, 271, 311]))
SOURCE = sc.Source("Ministry of Transport", provisional=(2025, 2026))


def test_verdicts_are_the_fixed_rules():
    rep = sc.check_article(["Road deaths rose by 15% in 2026", "Road deaths are up 15% since 2025", "Road deaths rose by 50% in 2026"],
                           DEATHS, source=SOURCE)
    assert [r.verdict for r in rep.rows] == [UNUSUAL_NOT, MISLEADING, WRONG]
    assert set(rep.counts) <= set(sc.article.VERDICTS)


def test_a_claim_without_a_table_is_listed_and_never_checked():
    rep = sc.check_article(["Road deaths rose by 15% in 2026", {"claim": "Over 60% of crashes involved speed", "data": None, "why": "needs another table"}],
                           DEATHS)
    assert [r.verdict for r in rep.rows] == [UNUSUAL_NOT, NOT_CHECKABLE]
    assert rep.rows[1].evidence == "needs another table" and rep.rows[1].report is None
    assert "needs another table" in str(rep) and "Over 60%" in str(rep)


def test_a_claim_that_cannot_be_read_is_not_checkable_and_does_not_stop_the_rest():
    rep = sc.check_article(["Road deaths rose by 15% in 2026", "Roads are getting better and better"], DEATHS)
    assert [r.verdict for r in rep.rows] == [UNUSUAL_NOT, NOT_CHECKABLE]


def test_each_claim_can_have_its_own_table_and_source():
    other = {2010: 50, 2015: 58, 2020: 66}
    rep = sc.check_article([("Road deaths rose by 15% in 2026", DEATHS), {"claim": "up 32% since 2010", "data": other, "source": "Somewhere"}],
                           source=SOURCE)
    assert rep.rows[0].source is SOURCE and rep.rows[1].source.name == "Somewhere"
    assert rep.rows[1].verdict == sc.article.UNCLEAR
    assert "Too few years in a row" in rep.rows[1].evidence


def test_source_dict_with_float_provisional_years_and_why_without_data():
    rep = sc.check_article(
        ["Road deaths rose by 15% in 2026", {"claim": "Over 60% involved speed", "why": "needs another table"}],
        DEATHS,
        source={"name": "MoT", "provisional": [2025.0, 2026.0]},
    )
    assert rep.rows[0].source.provisional == ("2025", "2026")
    assert "2025 and 2026" in rep.rows[0].warnings[0]
    assert rep.rows[1].verdict == NOT_CHECKABLE and rep.rows[1].report is None
    assert rep.rows[1].evidence == "needs another table"


def test_unless_picked_formats_small_chance_and_picked_caveat():
    import pandas as pd
    from pathlib import Path

    states = pd.read_csv(Path(__file__).parents[1] / "examples/state_income.csv")
    maine = states[states["state"] == "Maine"][["year", "income"]]
    rep = sc.check_article(["Household income in Maine is up 42% since 2015"], maine, source="US Census Bureau")
    assert rep.rows[0].report.ups_and_downs == "unless picked"
    assert "less than 1%" in rep.rows[0].evidence and " 0%" not in rep.rows[0].evidence
    assert "if the start was picked to suit" in rep.rows[0].evidence


def test_scramble_shift_emits_no_deprecation_warning():
    import warnings
    import numpy as np
    from statcrash.table import Scramble

    a = np.array(["2020-02-29", "2020-06-15", "2021-03-01"], dtype="M8[D]")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = Scramble._shift(a, np.array([1, -1, 4]))
    assert list(out.astype(str)) == ["2021-02-28", "2019-06-15", "2025-03-01"]


def test_provisional_years_warn_only_when_the_claim_rests_on_them():
    rep = sc.check_article(["Road deaths rose by 15% in 2026", "Road deaths fell by 29% since 2017"], DEATHS, source=SOURCE)
    assert "2025 and 2026" in rep.rows[0].warnings[0]
    assert "2026" in rep.rows[1].warnings[0] and "2025" not in rep.rows[1].warnings[0]
    assert "provisional" in str(rep)


def test_a_missing_source_is_said_and_optional():
    assert "Source not stated" in str(sc.check_article(["Road deaths rose by 15% in 2026"], DEATHS))
    assert "Source not stated" not in str(sc.check_article(["Road deaths rose by 15% in 2026"], DEATHS, source="Ministry of Transport"))


def test_one_sided_chance_is_about_half_the_two_sided_one_for_a_rise():
    rep = sc.check_claim("Road deaths rose by 15% in 2026", DEATHS)
    assert rep.one_sided is not None and 0.35 * rep.chance < rep.one_sided < 0.65 * rep.chance
    assert rep.to_dict()["chance_one_sided"] == rep.one_sided
    assert sc.check_claim("the highest since 2008", DEATHS).one_sided is None


def test_it_saves_as_text_and_json(tmp_path):
    rep = sc.check_article(["Road deaths rose by 15% in 2026"], DEATHS, source=SOURCE, title="t")
    assert json.loads(rep.save(tmp_path / "a.json").read_text())["claims"][0]["verdict"] == UNUSUAL_NOT
    assert rep.save(tmp_path / "a.txt").read_text().startswith("ARTICLE CHECK: t")
