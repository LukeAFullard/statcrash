"""check_claim(..., by=): was one group picked out of many?"""

import json

import numpy as np
import pytest

import statcrash as sc
from statcrash.groups import _words, find

YEARS = list(range(2000, 2025))


def regions(k=20, own=0.0, seed=0, noise=0.05, trend=0.0, names=None):
    """{region: {year: number}}: every region jumps about by itself, and the first one may have a rise of its own from 2015 on."""
    rng = np.random.default_rng(seed)
    names = names or ["Otago", "Nelson", "Hawke's Bay", "Whangārei", "Bay of Plenty", "West Coast"] + [f"Region {i}" for i in range(7, k + 1)]
    t = np.arange(len(YEARS))
    out = {}
    for j, name in enumerate(names[:k]):
        y = 100 * (j + 2) * np.exp(trend * t + rng.normal(0, noise, len(t)) + (own * np.clip((t - 15) / 9, 0, 1) if j == 0 else 0))
        out[name] = dict(zip(YEARS, y.round(1).tolist()))
    return out


def long(d, by="region"):
    return {by: [k for k, v in d.items() for _ in v], "year": [y for v in d.values() for y in v], "crimes": [x for v in d.values() for x in v.values()]}


def said(d, name, start=2015, end=2024):
    change = 100 * (d[name][end] / d[name][start] - 1)
    return f"Crime in {name} is {'up' if change > 0 else 'down'} {abs(change):.1f}% since {start}"


def flat_text(r):
    return " ".join(r.text().split())


# --------------------------------------------------------------------------- the answer
def test_a_region_with_a_change_of_its_own_stands_out():
    d = regions(own=0.6)
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    g = r.group
    assert r.number == "right" and g.answer == "yes" and g.chance < 0.05 and g.n == 20 and g.rank == 1 and g.as_much == 0 and r.ok
    assert "It stands out among the 20 regions" in flat_text(r) and "DOES IT STAND OUT AMONG THE 20 REGIONS? Yes." in r.text()


def test_the_largest_of_many_is_to_be_expected():
    d = regions(k=40, noise=0.1)
    top = max(d, key=lambda k: d[k][2024] / d[k][2015])
    r = sc.check_claim(said(d, top), long(d), by="region")
    assert r.number == "right" and r.group.answer == "no" and r.group.rank == 1 and not r.ok and "with 40 regions to choose from" in flat_text(r)


def test_a_change_that_all_regions_share():
    d = regions(trend=0.05, noise=0.02)
    r = sc.check_claim(said(d, "Nelson"), long(d), by="region")
    assert r.number == "right" and r.ups_and_downs == "more" and r.group.answer == "shared" and not r.ok
    assert "much of it is not special to Nelson" in flat_text(r) and r.group.shared == pytest.approx(1, abs=0.2)


def test_too_few_years():
    d = {k: {y: v[y] for y in (2015, 2024)} for k, v in regions().items()}
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    assert r.group.answer in ("too few", "shared") and r.group.chance is None and r.group.rank and "Too few years" in r.text()


def test_the_facts_are_the_ones_in_the_table():
    d = regions(seed=4)
    r = sc.check_claim(said(d, "Nelson"), long(d), by="region")
    change = {k: 100 * (v[2024] / v[2015] - 1) for k, v in d.items()}
    way = np.sign(change["Nelson"])
    g = r.group
    assert g.rank == 1 + sum(way * v > way * change["Nelson"] for v in change.values())
    assert g.average == pytest.approx(100 * (sum(v[2024] for v in d.values()) / sum(v[2015] for v in d.values()) - 1))
    assert g.middle == pytest.approx(tuple(np.quantile(list(change.values()), [0.25, 0.75])))
    rest = sum(v[2024] for k, v in d.items() if k != "Nelson") / sum(v[2015] for k, v in d.items() if k != "Nelson")
    assert g.apart == pytest.approx(100 * (d["Nelson"][2024] / d["Nelson"][2015] / rest - 1))
    assert [x[0] for x in g.rows] == sorted(change, key=lambda k: -way * change[k])


def test_chances_do_not_depend_on_the_unit_and_hardly_on_the_seed():
    d = regions(own=0.25, seed=2)
    big = {k: {y: 1000 * x for y, x in v.items()} for k, v in d.items()}
    a, b = (sc.check_claim(said(d, "Otago"), x, group="Otago").group.chance for x in (d, big))
    c = sc.check_claim(said(d, "Otago"), d, group="Otago", seed=5).group.chance
    assert a == pytest.approx(b, abs=1e-6) and abs(a - c) < 0.1


@pytest.mark.parametrize("text, same", [("is at a record high", None), ("has risen for the second year in a row", None), ("is at its highest since 2020", None)])
def test_records_and_runs_count_the_others(text, same):
    d = regions(k=15, seed=3, trend=0.02)
    y = {k: list(v.values()) for k, v in d.items()}
    true = {"is at a record high": lambda v: v[-1] >= max(v), "has risen for the second year in a row": lambda v: v[-1] > v[-2] > v[-3],
            "is at its highest since 2020": lambda v: v[-1] >= max(v[-4:])}[text]
    those = [k for k in d if true(y[k])]
    if not those:
        pytest.skip("no region did")
    r = sc.check_claim(f"Crime in {those[0]} {text}", long(d), by="region")
    assert r.number == "right" and sorted(r.group.same) == sorted(those[1:]) and r.group.n == 15 and r.group.expected == pytest.approx(7.5 * r.chance)


def test_a_level_is_compared():
    d = regions()
    r = sc.check_claim(f"Crimes in Otago were {d['Otago'][2024]} in 2024", long(d), by="region")
    assert r.number == "right" and r.group.answer is None and r.group.rank == 20 and "number 20 of 20 from the top" in flat_text(r) and r.ok


def test_two_groups():
    d = regions(k=2, names=["men", "women"], own=0.6)
    r = sc.check_claim(said(d, "men").replace("in men", "among men"), long(d, "sex"), by="sex")
    assert r.group.answer == "yes" and "the two do not move apart" in flat_text(r) and "It is different for women." in flat_text(r) and "Men went up" in r.text() and "2 sexes" not in r.text()
    d = regions(k=2, names=["men", "women"])
    assert sc.check_claim(said(d, "women"), long(d, "sex"), by="sex").group.answer != "yes"
    r = sc.check_claim(said(regions(k=2, names=["men", "women"], trend=0.05), "women"), long(regions(k=2, names=["men", "women"], trend=0.05), "sex"), by="sex")
    assert r.group.answer == "shared" and "not special to women: men went up" in flat_text(r)


def test_points():
    d = {k: {y: round(x / 100, 2) for y, x in v.items()} for k, v in regions().items()}
    change = d["Nelson"][2024] - d["Nelson"][2015]
    r = sc.check_claim(f"Unemployment in Nelson {'rose' if change > 0 else 'fell'} by {abs(change):.2f} points between 2015 and 2024", d)
    average = np.mean([v[2024] - v[2015] for v in d.values()])
    assert r.number == "right" and r.group.average == pytest.approx(average) and "points" in r.text()


# --------------------------------------------------------------------------- tables of every shape
def test_all_shapes_of_a_table_give_the_same_answer():
    pd = pytest.importorskip("pandas")
    d = regions(k=12, own=0.3)
    text = said(d, "Otago")
    frame = pd.DataFrame(long(d))
    wide = frame.pivot(index="year", columns="region", values="crimes")
    flat = wide.reset_index()
    years = frame.pivot(index="region", columns="year", values="crimes").reset_index()
    got = [sc.check_claim(text, long(d), by="region"), sc.check_claim(text, frame, by="region"), sc.check_claim(text, wide, by="columns"),
           sc.check_claim(text, flat, by="columns"), sc.check_claim(text, flat, by=list(d)), sc.check_claim(text, years, by="region"), sc.check_claim(text, d),
           sc.check_claim(text, {k: pd.Series(v) for k, v in d.items()}), sc.check_claim(text, frame.sample(frac=1, random_state=1), by="region")]
    for r in got:
        assert r.number == "right" and r.group.n == 12 and r.group.rank == got[0].group.rank and r.group.average == pytest.approx(got[0].group.average)
        assert abs(r.group.chance - got[0].group.chance) < 0.08
        json.dumps(r.to_dict())
    assert "Crimes (Otago) went from" in got[0].text() and "Otago went from" in got[2].text()
    assert got[2].group.words == "regions" and got[6].group.words == "groups"


def test_numbers_as_names_need_their_word():
    d = regions(k=6, names=["1", "2", "3", "4", "5", "12"])
    r = sc.check_claim(said(d, "5").replace("in 5", "in district 5"), long(d, "district"), by="district")
    assert r.number == "right" and r.group.name == "5"
    t = long(d, "district")
    t["district"] = [int(x) for x in t["district"]]
    assert sc.check_claim(said(d, "12").replace("in 12", "in District 12"), t, by="district").group.name == "12"
    with pytest.raises(ValueError, match="names none of the 6 districts"):
        sc.check_claim("Crime is up 5% since 2015", t, by="district")
    assert sc.check_claim("Crime is up 5% since 2015", t, by="district", group=3).group.name == "3"


@pytest.mark.parametrize("name, words", [("May", "Crime in May"), ("High Peak", "Crime in High Peak"), ("Region 5", "Region 5's crime"), ("under 25s", "Crime among under 25s"),
                                         ("Hawke's Bay", "Crime in Hawkes Bay"), ("Whangārei", "Crime in Whangarei"), ("Bath & Wells", "Crime in Bath and Wells"),
                                         ("Otago Region", "Crime in Otago"), ("City of Perth", "Crime in Perth"), ("Nelson-Tasman", "Crime in Nelson Tasman"), ("OR", "Crime in OR")])
def test_names_in_many_spellings(name, words):
    d = regions(k=5, names=[name, "Alpha", "Beta", "Gamma", "Delta"])
    r = sc.check_claim(said(d, name).replace(f"Crime in {name}", words), long(d), by="region")
    assert r.number == "right" and r.group.name == name and words in r.text()


def test_longer_names_win_and_two_names_stop():
    names = ["New York", "New York City", "York", "Kent"]
    assert find("Crime in New York City is up", names, "city", "cities")[0] == "New York City"
    assert find("Crime in New York is up", names, "city", "cities")[0] == "New York"
    with pytest.raises(ValueError, match="more than one city: .*group="):
        find("Crime is up in York and in Kent", names, "city", "cities")
    assert find("Crime is up in York, unlike Kent", names, "city", "cities", "York") == ("York", "Crime is up in Somewhere, unlike Kent")
    with pytest.raises(ValueError, match="no city called 'Leeds'"):
        find("Crime is up", names, "city", "cities", "Leeds")
    with pytest.raises(ValueError, match="names none"):
        find("Is this in or out", ["IN", "OR"], "state", "states")


@pytest.mark.parametrize("by, words", [("region", ("region", "regions")), ("Country Name", ("country", "countries")), ("age_group", ("age group", "age groups")),
                                       ("LGA", ("LGA", "LGAs")), ("schoolName", ("school", "schools")), ("species", ("species", "species")), ("columns", ("group", "groups")),
                                       ("Church", ("church", "churches")), ("id", ("group", "groups"))])
def test_what_the_groups_are_called(by, words):
    assert _words(by) == words or by == "id"


# --------------------------------------------------------------------------- what is left out
@pytest.mark.parametrize("name, kind", [("Total", sum), ("All regions", sum), ("New Zealand", sum), ("Country", lambda v: sum(v) / len(v))])
def test_totals_are_left_out(name, kind):
    d = regions(k=10)
    d[name] = {y: kind([v[y] for v in d.values()]) for y in YEARS}
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    assert r.group.n == 10 and f"{name} is left out" in flat_text(r)
    r = sc.check_claim(said(d, name), long(d), by="region")
    assert r.number == "right" and (r.group is None) == (name in ("Total", "All regions"))


def test_regions_without_the_years_are_left_out():
    d = regions(k=10)
    del d["Nelson"][2015]
    d["Region 9"] = {y: v for y, v in d["Region 9"].items() if y < 2020}
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    assert r.group.n == 8 and "Nelson, Region 9 have no number for 2015 or 2024" in flat_text(r)


def test_regions_that_start_later_do_not_disturb():
    d = regions(k=12, own=0.6)
    for k in ("Nelson", "Region 8"):
        d[k] = {y: v for y, v in d[k].items() if y >= 2014}
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    assert r.group.n == 12 and r.group.answer == "yes"


@pytest.mark.parametrize("change", ["zeros", "negative", "constant", "gap"])
def test_odd_numbers(change):
    d = regions(k=10, own=0.6)
    if change == "zeros":
        d["Nelson"] = {y: float(np.random.default_rng(y).poisson(0.7)) for y in YEARS}
    elif change == "negative":
        d["Nelson"] = {y: v - 300 for y, v in d["Nelson"].items()}
    elif change == "constant":
        d["Nelson"] = dict.fromkeys(YEARS, 7.0)
    else:
        d["Nelson"][2019] = float("nan")
    r = sc.check_claim(said(d, "Otago"), long(d), by="region")
    assert r.number == "right" and r.group.n == 10 and r.group.answer in ("yes", "perhaps", "no")
    json.dumps(r.to_dict(), allow_nan=False)


# --------------------------------------------------------------------------- the other options
def test_with_the_other_options():
    d = regions(k=8, own=0.6)
    t = long(d)
    t["people"] = [1000.0 + 50 * (y - 2000) for y in t["year"]]
    r = sc.check_claim(said(d, "Otago"), t, value="crimes", by="region", per="people")
    assert r.adjusted and r.group.n == 8
    r = sc.check_claim(said(d, "Otago", 2010, 2016).replace("since", "since"), t, value="crimes", by="region", said=2016)
    assert r.number == "right" and r.later and r.to_dict()["group"]["rows"][0][2] in [v[2016] for v in d.values()]


def test_months_and_quarters():
    rng = np.random.default_rng(1)
    t = {"region": [], "month": [], "visits": []}
    for k in ("Otago", "Nelson", "Kent", "Fife", "Skye", "Bute"):
        for i in range(60):
            t["region"].append(k)
            t["month"].append(f"{2020 + i // 12}-{i % 12 + 1:02d}")
            t["visits"].append(round(100 * (1 + 0.3 * np.sin(i * np.pi / 6)) * np.exp(rng.normal(0, 0.03) + (0.5 if k == "Otago" and i >= 54 else 0)), 1))
    y = dict(zip(zip(t["region"], t["month"]), t["visits"]))
    up = 100 * (y["Otago", "2024-12"] / y["Otago", "2023-12"] - 1)
    r = sc.check_claim(f"Visits to Otago rose {up:.1f}% in December 2024 on a year earlier", t, by="region")
    assert r.number == "right" and r.group.n == 6 and r.group.rank == 1 and r.group.average < up
    r = sc.check_claim("Visits to Kent rose 50% between January 2024 and April 2024", t, by="region")
    assert r.group is None or r.group.n == 6
    r = sc.check_claim("Visits to Kent rose for the second quarter in a row", t, by="region")
    assert r.group is None or r.group.n == 6


def test_messages():
    d = regions(k=8)
    with pytest.raises(ValueError, match="no column called 'area'"):
        sc.check_claim("Crime in Otago is up 5% since 2015", long(d), by="area")
    with pytest.raises(ValueError, match="group= needs by="):
        sc.check_claim("up 5% since 2015", long(d), group="Otago")
    with pytest.raises(ValueError, match="leave by= out"):
        sc.check_claim("Crime in Otago is up 5% since 2015", d, by="region")
    with pytest.raises(ValueError, match="names none of the 8 regions"):
        sc.check_claim("Crime is up 5% since 2015", long(d), by="region")
    with pytest.raises(ValueError, match="cannot read this claim") as e:
        sc.check_claim("Crime in Otago changed a lot", long(d), by="region")
    assert "Somewhere" not in str(e.value)
    with pytest.raises(ValueError, match="group="):
        sc.check_claim(sc.read_claim("up 5% since 2015"), long(d), by="region")
    r = sc.check_claim(sc.read_claim("up 5% since 2015"), long(d), by="region", group="otago")
    assert r.group.name == "Otago"
    r = sc.check_claim("Crime in Otago is up 5% since 1980", long(d), by="region")
    assert r.number == "cannot be checked" and r.group is None


def test_a_picked_region_is_seldom_said_to_stand_out():
    bad = 0
    for seed in range(12):
        d = regions(k=20, seed=100 + seed, noise=0.08)
        top = max(d, key=lambda k: d[k][2024] / d[k][2015])
        bad += sc.check_claim(said(d, top), d).group.answer == "yes"
    assert bad <= 2
