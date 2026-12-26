"""check_claim: a quoted statistic against the series it comes from."""

import json
import math

import numpy as np
import pytest

import statcrash as sc
from statcrash.claims import _judge
from statcrash.reading import NotUnderstood, When, read_claim

Y = dict(zip(range(2010, 2021), [50, 52, 51, 55, 54, 58, 60, 59, 63, 62, 66]))


# --------------------------------------------------------------------------- reading
@pytest.mark.parametrize("text, kind, direction, amount, unit, bound, start, end, back", [
    ("Exports have risen by 30% since 2015", "change", 1, 30, "percent", None, When(2015), None, None),
    ("Crime is up 12 per cent since 2010.", "change", 1, 12, "percent", None, When(2010), None, None),
    ("Violent crime down by a third in the last ten years", "change", -1, 100 / 3, "percent", "about", None, None, (10, "year")),
    ("Waiting lists have doubled since January 2019", "change", 1, 2, "times", "about", When(2019, 1), None, None),
    ("House prices have more than doubled since 2005", "change", 1, 2, "times", "least", When(2005), None, None),
    ("The number of buses fell by 1,900 between 2010 and 2020", "change", -1, 1900, "number", None, When(2010), When(2020), None),
    ("Real wages are 3 percentage points higher than in 2008", "change", 1, 3, "points", None, When(2008), None, None),
    ("Rents rose 9.8% in 2023", "change", 1, 9.8, "percent", None, None, When(2023), (1, "year")),
    ("Food bank use has increased tenfold over the past decade", "change", 1, 10, "times", "about", None, None, (10, "year")),
    ("Homelessness has gone up by two-thirds since 2010", "change", 1, 200 / 3, "percent", "about", When(2010), None, None),
    ("Arrests in 2022 were 20% lower than in 2012", "change", -1, 20, "percent", None, When(2012), When(2022), None),
    ("Deaths were 5% above 2019 levels in 2021", "change", 1, 5, "percent", None, When(2019), When(2021), None),
    ("The death rate was around 9 times lower in 2021 than it was in 1950", "change", -1, 9, "times", "about", When(1950), When(2021), None),
    ("Spending is up £3.2bn since 2015", "change", 1, 3.2e9, "number", None, When(2015), None, None),
    ("Admissions were up 14% in March 2022 compared with March 2021", "change", 1, 14, "percent", None, When(2021, 3), When(2022, 3), None),
    ("Prices rose by 3.4% in the 12 months to November 2026", "change", 1, 3.4, "percent", None, None, When(2026, 11), (12, "month")),
    ("CO2 is 50% higher than in 1960", "change", 1, 50, "percent", None, When(1960), None, None),
    ("It has risen by 1062% since 1992", "change", 1, 1062, "percent", None, When(1992), None, None),
    ("Up to 30% fewer birds than in 1990", "change", -1, 30, "percent", "most", When(1990), None, None),
    ("There has been no warming since 1998", "flat", 1, None, None, None, When(1998), None, None),
    ("Child poverty hasn't risen since 2010", "flat", 1, None, None, None, When(2010), None, None),
    ("Unemployment is at its lowest since 1974", "record", -1, None, None, None, When(1974), None, None),
    ("Inflation hits 40-year high", "record", 1, None, None, None, None, None, (40, "year")),
    ("2020 was the warmest year on record", "record", 1, None, None, None, "first", When(2020), None),
    ("More people are in work than ever", "record", 1, None, None, None, "first", None, None),
    ("Deaths have fallen for the third consecutive year", "run", -1, None, None, None, None, None, (3, "year")),
    ("The fifth annual rise in a row", "run", 1, None, None, None, None, None, (5, "year")),
    ("Emissions have fallen every year since 2012", "run", -1, None, None, None, When(2012), None, None),
])
def test_reads_a_claim(text, kind, direction, amount, unit, bound, start, end, back):
    c = read_claim(text)
    assert (c.kind, c.direction, c.unit, c.bound, c.start, c.end, c.back) == (kind, direction, unit, bound, start, end, back)
    assert c.amount == (amount if amount is None else pytest.approx(amount))


@pytest.mark.parametrize("text, values, start, end", [
    ("Unemployment fell from 6.1% to 4.2% between 2013 and 2022", (6.1, 4.2), 2013, 2022),
    ("Net migration rose from 245,000 in 2012 to 745,000 in 2022", (245000, 745000), 2012, 2022),
    ("Spending on research rose to 1.37% in 2018, up from 1.23% in 2015", (1.23, 1.37), 2015, 2018),
    ("There were 558,988 births in 2025, 1.5% fewer than in 2024", (None, 558988), 2024, 2025),
    ("Costs rose from $7.3 billion a year in 2008 to $10.2 billion in 2014", (7.3e9, 10.2e9), 2008, 2014),
])
def test_reads_the_values(text, values, start, end):
    c = read_claim(text)
    assert c.values == pytest.approx(values) if None not in values else c.values == values
    assert (c.start.year, c.end.year) == (start, end)


@pytest.mark.parametrize("text", [
    "", "Crime is up", "Prices will rise 5% by 2030", "up 20% and up 10% since 2010", "crime isn't up 10% since 2015", "prices are up 3-4% since 2015", "waiting lists are at 7.6m, a record high", "Deaths fell for age groups 50 to 54 between 2024 and 2025",
    "In 2024, only three countries had rates above 100, down from 41 countries in 2000", "Theft went from 19% to 41% but has since dropped to 33%",
    "This was a slight increase from 82% in 2024", "Life expectancy was thirty years lower than Japan's in 2021",
    "The ten warmest years on record were in the last decade", "It rose each year since they were first recorded in 2021",
    "An average house cost two or three times the average income thirty years ago", "It fell from 2015 to 2012 by 5%",
    "Prices could rise 5% if taxes rose 2% since 2015", "Crime fell to a third since 1990", "It fell 19%, from 15 to 10, between 2010 and 2020",
    "Prices have risen since the 1950s", "Violent crime has gone up 50% under Labour", "Prices rose 5% in a year and wages rose 3% in a year",
    # another place, a plan, a speed, a revised or relative number, a group
    "London prices are 50% higher than in the north", "The government plans to increase spending from 2.5% to 3.5% in 2035", "Prices are set to rise 5%",
    "Exports grew twice as fast as imports since 2015", "Deaths were 5% above the five-year average in 2022", "Growth in 2023 was revised down from 0.7% to 0.6%",
    "The second biggest fall since 2008", "Sales were almost at a record high in 2020", "Net migration has fallen from record levels", "The record is 54.7 billion, set in 2012",
    "Inflation rises to 3.6% after petrol prices hit record high", "Bitcoin has fallen by 46.5% so far in 2026", "Sales are up two and a half times since 2015",
    "Sales rose by 3,700% in the first nine months of the year, compared with the same period in 2025", "The 11th consecutive year-on-year decline in sales",
    "The biggest fall was in the north", "Two of the three biggest falls since 2008 were in 2020",
])
def test_stops_when_it_is_not_sure(text):
    with pytest.raises(NotUnderstood):
        read_claim(text)


@pytest.mark.parametrize("text, expected", [
    # so much a year
    ("Prices rose 2% a year between 2010 and 2020", dict(kind="change", amount=2, unit="percent", every=(1, "year"), start=When(2010), end=When(2020))),
    ("It has warmed by 1 degree per decade in the past 30 years", dict(kind="change", amount=1, unit="number", every=(10, "year"), back=(30, "year"))),
    ("Prices have risen by 3% each year since 2010", dict(kind="change", amount=3, every=(1, "year"), start=When(2010))),
    ("Unemployment fell by 0.2 percentage points a year since 2010", dict(kind="change", direction=-1, unit="points", every=(1, "year"))),
    # months, quarters and the year to a month
    ("GDP grew by 0.5% in the first quarter of 2021", dict(kind="change", amount=0.5, end=When(2021, 3, 3), back=(1, "quarter"), open=True)),
    ("House prices rose 7.1% in the year to June", dict(kind="change", amount=7.1, end=When(None, 6), back=(1, "year"), open=False)),
    ("Wages rose 5% in the three months to May compared with a year earlier", dict(kind="change", end=When(None, 5, 3), back=(1, "year"))),
    ("Car sales fell 3% on the previous month", dict(kind="change", direction=-1, back=(1, "month"))),
    # the biggest change and the first one
    ("the biggest fall since 2008", dict(kind="record", of="change", direction=-1, start=When(2008))),
    ("The biggest annual rise in unemployment in ten years", dict(kind="record", of="change", direction=1, over="year", back=(10, "year"))),
    ("Food prices rose at their slowest pace since March 2022", dict(kind="record", of="change", gentle=True, start=When(2022, 3))),
    ("The first rise since March 2026", dict(kind="first", direction=1, start=When(2026, 3), level=None)),
    ("Hospital admissions rose for the first time in five years", dict(kind="first", direction=1, back=(5, "year"))),
    ("Unemployment is above 4% for the first time since 2021", dict(kind="first", direction=1, level=4, start=When(2021))),
    # runs without a year
    ("Unemployment fell for the fifth quarter in a row", dict(kind="run", direction=-1, run=5, over="quarter")),
    ("House prices have fallen for six months in a row", dict(kind="run", direction=-1, run=6, over="month")),
    # one number
    ("Unemployment was 4.2% in 2024", dict(kind="level", level=4.2, percent=True, end=When(2024))),
    ("One in four adults has diabetes", dict(kind="level", level=25, bound="about", percent=True)),
    ("Unemployment is now below 5%", dict(kind="level", level=5, bound="most")),
    ("The proportion of people who fell ill and were tested was 83% in 2025", dict(kind="level", level=83, end=When(2025))),
    ("1,200 people died on the roads in 2024", dict(kind="level", level=1200, end=When(2024))),
    ("Applications topped 34,000 in 2024", dict(kind="level", level=34000, bound="least")),
    # numbers in words, exact days, words that a number belongs to
    ("Revenue for the three months ended Oct. 31 rose two per cent", dict(kind="change", amount=2, unit="percent", end=When(None, 10, 3))),
    ("Sales are up two and a half per cent since 2015", dict(kind="change", amount=2.5, unit="percent")),
    ("Applications dropped below 34,000 in 2024", dict(kind="change", direction=-1, amount=None, values=(None, 34000), end_bound="most")),
    ("Sales rose by a record 12% in 2021", dict(kind="record", of="change", direction=1, amount=12, start="first", end=When(2021))),
    ("Rents have not risen this fast since 2008", dict(kind="record", of="change", direction=1, start=When(2008))),
    ("More people died in 2020 than in any year since 1940", dict(kind="record", of="value", direction=1, start=When(1940), end=When(2020))),
    ("Debt interest was 8.1bn, a record figure for November", dict(kind="record", level=8.1e9, same_month=True, end=When(None, 11))),
    ("Auckland's market has recorded an average annual growth of just 0.8 percent over the past decade", dict(kind="change", amount=0.8, every=(1, "year"), back=(10, "year"))),
    ("Sales volumes rose by a better than expected 0.3% in November from the previous month", dict(kind="change", amount=0.3, end=When(None, 11), back=(1, "month"))),
    # the same words in another order, and parts that are left out
    ("Tax is at its highest level since the 1950s", dict(kind="record", of="value", direction=1)),
    ("Hospital admissions among 25-34 year olds up 10% since 2015", dict(kind="change", amount=10, start=When(2015))),
    ("Average rent is £1,200 a month, up 7% on last year", dict(kind="change", amount=7, values=(None, 1200), back=(1, "year"))),
    ("Sea ice shrank by 12% between 1979 and 2020, as the oceans warmed", dict(kind="change", amount=12, ignored=["as the oceans warmed"])),
    ("The minister said that crime has fallen by 10% since 2015", dict(kind="change", direction=-1, amount=10)),
])
def test_reads_everyday_sentences(text, expected):
    c = read_claim(text)
    got = {k: getattr(c, k) for k in expected}
    assert got == {k: pytest.approx(v) if isinstance(v, float) else v for k, v in expected.items()}


def test_says_what_it_can_read():
    with pytest.raises(ValueError, match='(?s)since when.*"up 30% since 2015"'):
        sc.check_claim("Crime is up", Y)


# --------------------------------------------------------------------------- the number
def test_rounding_and_words():
    assert _judge(32.4, 32, 1) == "right" and _judge(32.6, 32, 1) == "nearly right" and _judge(38, 32, 1) == "wrong"
    assert _judge(3.24, 3.2, 0.1) == "right" and _judge(0.4, 0, 1) == "right"
    assert _judge(35, 30, 1, "least") == "right" and _judge(28, 30, 1, "least") == "nearly right" and _judge(20, 30, 1, "least") == "wrong"
    assert _judge(5, 30, 1, "most") == "right" and _judge(45, 30, 1, "most") == "wrong"
    assert _judge(32, 30, 1, "about") == "right" and _judge(math.nan, 30, 1) == "cannot be checked"


@pytest.mark.parametrize("text, number", [
    ("up 32% since 2010", "right"), ("up 30% since 2010", "nearly right"), ("up 20% since 2010", "wrong"), ("down 32% since 2010", "wrong"),
    ("up by almost a third since 2010", "right"), ("up by 16 points since 2010", "right"), ("rose by 16 since 2010", "right"),
    ("rose from 50 to 66 since 2010", "right"), ("rose from 50 to 70 since 2010", "wrong"), ("has doubled since 2010", "wrong"),
    ("up since 2010", "right"), ("down since 2010", "wrong"), ("it was 63 in 2018", "right"), ("it was 70 in 2018", "wrong"),
    ("the highest since 2010", "right"), ("the lowest since 2010", "wrong"), ("a record high in 2019", "wrong"), ("a record 66", "right"),
    ("rose for the second year in a row in 2016", "right"), ("rose every year since 2010", "wrong"),
])
def test_the_number(text, number):
    assert sc.check_claim(text, Y).number == number


@pytest.mark.parametrize("data, text, hint", [
    ({2010: 10, 2015: 12, 2020: 14}, "up 4% since 2010", "percentage points"),
    ({2010: 10, 2015: 12, 2020: 14}, "up 40 points since 2010", "right in percent"),
    ({2010: 100, 2015: 180, 2020: 300}, "up 300% since 2010", "up to 300% of what it was, which is a rise of 200%"),
    ({2010: 100, 2015: 180, 2020: 300}, "up 67% since 2010", "share of the last value|start in 2015"),
    ({2010: 100, 2015: 180, 2020: 90}, "up 10% since 2010", "but it fell"),
    ({2010: 100, 2015: 60, 2020: 90}, "up 50% since 2010", "start in 2015"),
    ({2010: 100, 2019: 150, 2020: 180}, "up 50% since 2010", "newer number"),
])
def test_says_what_would_be_right(data, text, hint):
    import re

    r = sc.check_claim(text, data)
    assert r.number == "wrong" and re.search(hint, " ".join(r.instead)) and r.instead[0] in " ".join(r.text().split())


@pytest.mark.parametrize("text, why", [
    ("up 30% since 2005", "starts in 2010, after 2005"), ("up 30% between 2012 and 2030", "ends in 2030"), ("up 3% in the last 20 years", "is earlier"),
    ("up 3% since May 2015", "about months"),
])
def test_cannot_be_checked(text, why):
    r = sc.check_claim(text, Y)
    assert r.number == "cannot be checked" and why in r.why and r.text().startswith("RESULT: This claim cannot be checked") and not r.ok


def test_percent_of_a_number_below_zero():
    r = sc.check_claim("up 30% since 2010", {2010: -1.0, 2011: 0.5, 2012: 2.0})
    assert r.number == "cannot be checked" and "above zero" in r.why


# --------------------------------------------------------------------------- the start year
def noisy(slope=0.0, n=40, seed=0, sd=1.0, level=50.0):
    e = np.random.default_rng(seed).normal(0, sd, n)
    return {1985 + i: float(level + slope * i + e[i]) for i in range(n)}


def test_a_start_that_was_picked():
    t = noisy()
    t[2010] = 40.0
    r = sc.check_claim("up more than 20% since 2010", t)
    assert r.number == "right" and r.start_year == "decides" and not r.ok
    assert "it depends on the start" in r.text() and "2010 was low for its time" in r.text() and "<- the claim" in r.text()


def test_a_start_next_to_the_end():
    t = noisy(n=30)
    t.update({2012: 40.0, 2014: 51.0})
    r = sc.check_claim("up more than 20% since 2012", {y: v for y, v in t.items() if y != 2013 and y <= 2014})
    assert r.start_year is None or r.start_year == "decides"
    t[2013] = 50.0
    r = sc.check_claim("up more than 20% since 2012", t, said=2013)
    assert r.start_year == "decides" and "average of 2009 to 2011" in " ".join(r.text().split())


def test_a_steady_rise_does_not_depend_on_the_start():
    r = sc.check_claim("up since 1990", noisy(slope=1.0))
    assert r.ok and r.start_year == "fits" and r.ups_and_downs == "more" and r.chance < 0.05


def test_last_year_is_nobodys_choice():
    r = sc.check_claim("up in the last year", {**noisy(), 2024: 53.0})
    assert r.others == [] and r.start_year is None and "earlier changes from one year to the next" in r.text()


# --------------------------------------------------------------------------- ordinary ups and downs
def test_nothing_lasting_is_seldom_called_a_real_change():
    rng, false, n = np.random.default_rng(5), 0, 60
    for k in range(n):
        e = rng.normal(size=40)
        x = 100 + (np.cumsum(e) if k % 2 else e)
        t = {1985 + i: float(v) for i, v in enumerate(x)}
        r = sc.check_claim(f"{'up' if x[-1] > x[5] else 'down'} since 1990", t)
        false += r.ups_and_downs == "more"
    assert false <= 7


def test_too_few_years():
    r = sc.check_claim("up since 2010", {2010: 1.0, 2011: 2.0, 2012: 3.0})
    assert r.number == "right" and r.ups_and_downs == "too few" and "At least six" in r.text()


def test_pause_in_a_rise():
    rng = np.random.default_rng(2)
    goes_on = {1950 + i: float(10 + 0.1 * i + v) for i, v in enumerate(rng.normal(0, 1, 60))}
    goes_on[2000] = goes_on[2009] + 0.3
    r = sc.check_claim("has not risen since 2000", goes_on)
    assert r.number in ("right", "nearly right") and r.ups_and_downs == "ordinary" and "does not show that" in r.text() and not r.ok
    stopped = {1950 + i: float(10 + 0.5 * min(i, 40) + v) for i, v in enumerate(rng.normal(0, 0.5, 60))}
    r = sc.check_claim("has not risen since 1991", stopped)
    assert r.number != "wrong" and r.ups_and_downs in ("more", "unless picked")


def test_record_and_run():
    r = sc.check_claim("the highest on record", Y)
    text = " ".join(r.text().split())
    assert r.record["rank"] == 1 and "No earlier year" in text and "3 above the next one, 63 in 2018" in text
    r = sc.check_claim("the highest since 2010 in 2019", Y)
    assert r.number == "wrong" and "number 2 from the top" in " ".join(r.text().split())
    r = sc.check_claim("rose every year since 2010", Y)
    assert r.record["breaks"] == ["2012", "2014", "2017", "2019"]


# --------------------------------------------------------------------------- other things that mislead
def monthly(end="2024-09"):
    pd = pytest.importorskip("pandas")
    d = pd.date_range("2010-01-01", end + "-01", freq="MS")
    y = 100 + 15 * np.cos((d.month.to_numpy() - 7) / 12 * 2 * np.pi) + np.random.default_rng(3).normal(0, 1, len(d))
    return pd.DataFrame({"date": d, "visits": y.round(1)})


def test_unfinished_year():
    r = sc.check_claim("up since 2012", monthly())
    assert r.series.partial[:2] == (2024, 9) and r.to_dict()["end"] == "2023" and "not finished" in r.text()
    r = sc.check_claim("up 5% between 2012 and 2024", monthly())
    assert r.number == "cannot be checked" and "not finished" in r.why


def flat(end, start=(2010, 1), skip=()):
    """The same number in every month: any change that is found comes from missing months."""
    return {f"{y}-{m:02d}": 100.0 for y in range(2010, 2025) for m in range(1, 13) if start <= (y, m) <= end and (y, m) not in skip}


@pytest.mark.parametrize("month", range(1, 12))
def test_a_year_with_any_month_missing_at_its_end_is_unfinished(month):
    r = sc.check_claim("fallen by 17% since 2010", flat((2024, month)), how="sum")
    assert r.number == "wrong" and r.values == (1200, 1200) and r.to_dict()["end"] == "2023" and f"({month} of 12 months)" in " ".join(r.text().split())


@pytest.mark.parametrize("month", range(2, 13))
def test_a_first_year_that_starts_late_is_not_used(month):
    r = sc.check_claim("risen by 20% since 2010", flat((2024, 12), (2010, month)), how="sum")
    assert r.number == "cannot be checked" and "2010 is not complete" in r.why
    assert sc.check_claim("risen by 20% since 2011", flat((2024, 12), (2010, month)), how="sum").values == (1200, 1200)


def test_a_missing_month_inside_a_year():
    t = flat((2024, 12), skip={(2015, 6)})
    assert sc.check_claim("fallen by 8% between 2014 and 2015", t, how="sum").number == "cannot be checked"
    assert sc.check_claim("unchanged between 2014 and 2015", t).number == "right"  # an average can do without


def test_samples_taken_in_other_months_each_year():
    rng = np.random.default_rng(2)
    t = {f"{y}-{m:02d}": 5.0 + 0.1 * (y - 2005) for y in range(2005, 2025) for m in sorted(rng.choice(np.arange(1, 13), 6, replace=False))}
    assert sc.check_claim("up since 2006", t).number == "right"


def test_season():
    r = sc.check_claim("up 35% between January 2020 and July 2020", monthly())
    assert r.seasonal and not r.ok and "every year between Jan and Jul" in r.text()
    r = sc.check_claim("up between July 2012 and July 2020", monthly())
    assert r.season is None and r.series.every == 12 and r.series.word == "year"


def test_divided_by_the_population():
    pd = pytest.importorskip("pandas")
    t = pd.DataFrame({"year": range(2000, 2021), "crimes": np.linspace(1000, 1200, 21), "people": np.linspace(1e6, 1.5e6, 21)})
    r = sc.check_claim("crime is up 20% since 2000", t, "crimes", per="people")
    assert r.number == "right" and r.turned and not r.ok and "divided by people, it went down 20%" in " ".join(r.text().split())
    r = sc.check_claim("crime is down 20% since 2000", t, "crimes", per="people")
    assert r.number == "wrong" and "after dividing by people" in r.instead[0]
    r = sc.check_claim("crime is up 20% since 2000", dict(zip(t.year, t.crimes)), per=dict(zip(t.year, t.people)))
    assert r.adjusted[1] == pytest.approx(-20)


def test_said_in():
    r = sc.check_claim("the highest since 2010", Y, said=2018)
    assert r.number == "right" and r.to_dict()["end"] == "2018" and r.later[-1] == ("2020", 66.0) and "SINCE THEN" in r.text()


# --------------------------------------------------------------------------- tables as people have them
def test_many_kinds_of_tables():
    pd = pytest.importorskip("pandas")
    years, vals = list(Y), list(Y.values())
    want = sc.check_claim("up 32% since 2010", Y).to_dict()
    index = pd.PeriodIndex([str(y) for y in years], freq="Y")
    for data in (pd.DataFrame({"year": years, "n": vals}), pd.Series(vals, index=years), pd.Series(vals, index=index), {"year": years, "n": vals},
                 pd.DataFrame({"when": [f"{y}/{(y + 1) % 100:02d}" for y in years], "n": vals}),
                 pd.DataFrame({"date": [f"{y}-06-30" for y in years], "n": [f"{v:,}" for v in vals]}).astype({"n": float}),
                 pd.DataFrame([vals], columns=[str(y) for y in years])):
        got = sc.check_claim("up 32% since 2010", data).to_dict()
        assert (got["number"], got["values"], got["start"], got["end"]) == ("right", want["values"], "2010", "2020")


def test_year_and_month_columns():
    m = monthly()
    t = {"year": m.date.dt.year.to_numpy(), "mo": m.date.dt.month.to_numpy(), "visits": m.visits.to_numpy()}
    a, b = (sc.check_claim("up between July 2012 and July 2020", x, "visits") for x in (t, m))
    assert a.values == b.values


def test_clear_errors():
    pd = pytest.importorskip("pandas")
    t = pd.DataFrame({"year": list(Y), "a": 1.0, "b": 2.0})
    with pytest.raises(ValueError, match="which column holds the numbers.*a, b"):
        sc.check_claim("up since 2010", t)
    with pytest.raises(ValueError, match="no column called 'c'"):
        sc.check_claim("up since 2010", t, "c")
    with pytest.raises(ValueError, match="which column holds the time"):
        sc.check_claim("up since 2010", t[["a"]], "a")
    with pytest.raises(ValueError, match="what each row is with by="):
        sc.check_claim("up since 2010", pd.DataFrame([[1, 2, 3, 4]] * 2, columns=["2010", "2011", "2012", "2013"]))
    with pytest.raises(ValueError, match="below a limit"):
        sc.check_claim("up since 2010", {"year": [2010, 2011], "x": ["<5", "7"]}, "x")
    r = sc.check_claim("up since 2010", pd.concat([t, t]), "a")
    assert "name their column with by=" in " ".join(r.text().split())


def test_report_and_dictionary():
    r = sc.check_claim("up 32% since 2010", Y)
    d = json.loads(json.dumps(r.to_dict()))
    assert d["claim"] == "up 32% since 2010" and d["actual"] == pytest.approx(32) and d["fair"].startswith("The value: 66 in 2020, up 32%")
    assert str(r) == repr(r) and max(map(len, r.text().splitlines())) <= 110
    assert sc.check_claim("up 32% since 2010", Y, seed=0).to_dict() == r.to_dict()
    for word in ("misleading", "liar", "lying", "dishonest"):
        assert word not in r.text()


# --------------------------------------------------------------------------- rates, quarters, biggest changes, firsts
def months(values, first="2020-01"):
    y, m = map(int, first.split("-"))
    return {f"{(12 * y + m - 1 + i) // 12}-{(m - 1 + i) % 12 + 1:02d}": float(v) for i, v in enumerate(values)}


GROWS = {2010 + i: 100 * 1.03**i for i in range(11)}  # 3% a year


@pytest.mark.parametrize("text, data, number", [
    ("rose 3% a year since 2010", GROWS, "right"), ("rose 3.4% a year since 2010", GROWS, "wrong"), ("rose 34% a decade since 2010", GROWS, "right"),
    ("rose 34% since 2010", GROWS, "right"), ("fell 3% a year since 2010", GROWS, "wrong"),
    ("rose by 1.6 a year since 2010", Y, "right"), ("rose by 16 a year since 2010", Y, "wrong"),
    ("the biggest rise since 2016", Y, "right"), ("the biggest rise since 2010", Y, "right"), ("the biggest fall since 2010", Y, "wrong"),
    ("the smallest rise since 2010", Y, "wrong"), ("rose by a record 4 in 2013", Y, "right"), ("rose by a record 5 in 2013", Y, "wrong"),
    ("the first rise in two years", {2015: 5, 2016: 4, 2017: 3, 2018: 2, 2019: 4}, "right"), ("the first rise since 2016", Y, "wrong"),
    ("above 62 for the first time in 2018", Y, "right"), ("above 62 for the first time in 2020", Y, "wrong"),
    ("above 10 for the first time since 2010 in 2015", {2010: 10.2, 2011: 9, 2012: 9.4, 2013: 9.8, 2014: 9.9, 2015: 10.0}, "right"),
    ("hits 10 for the first time since 2010 in 2015", {2010: 10.2, 2011: 9, 2012: 9.4, 2013: 9.8, 2014: 9.9, 2015: 9.96}, "nearly right"),
    ("dropped below 60 in 2017", Y, "right"), ("dropped below 55 in 2017", Y, "wrong"), ("topped 60 in 2018", Y, "right"), ("topped 70 in 2018", Y, "wrong"),
    ("unchanged at 60 in 2016", {2015: 60.2, 2016: 59.8}, "right"), ("unchanged at 70 in 2016", {2015: 60.2, 2016: 59.8}, "wrong"),
    ("was 5.8% in 2015", {2014: 0.054, 2015: 0.058}, "right"), ("rose from 5.4% to 5.8% between 2014 and 2015", {2014: 0.054, 2015: 0.058}, "right"),
    ("fell by 3 (5%) in 2012", {2011: 60, 2012: 57}, "right"), ("fell by 3 (9%) in 2012", {2011: 60, 2012: 57}, "wrong"),
])
def test_the_number_of_new_kinds(text, data, number):
    r = sc.check_claim(text, data)
    assert r.number == number, r.text()
    json.dumps(r.to_dict())


def test_months_quarters_and_the_year_to_a_month():
    t = months(range(100, 136))  # Jan 2020 to Dec 2022, one more each month
    for text, number in [
        ("rose 9.9% in the year to June", "right"),  # 129 against 117 is 10.3%, and the twelve months to June against the twelve before: 10.8%
        ("rose 10.3% in the year to June", "right"), ("rose 10.8% in the year to June", "right"), ("rose 10.3% in June on a year earlier", "right"),
        ("rose 10.8% in June on a year earlier", "nearly right"), ("rose 14% in June on a year earlier", "wrong"), ("rose 0.8% in June", "right"), ("rose 10.3% in June", "right"), ("rose 4% in June", "wrong"),
        ("rose 2.4% in the second quarter of 2022", "right"), ("rose 2.4% in the three months to June 2022", "right"), ("rose for the fourth quarter in a row", "right"),
        ("fell for the third month in a row", "wrong"), ("the highest for any June on record in June 2021", "right"), ("was 128 in the second quarter of 2022", "right"),
    ]:
        if text.startswith("rose 9.9%"):
            number = "nearly right"
        r = sc.check_claim(text, t)
        assert r.number == number, r.text()
    r = sc.check_claim("rose 10.3% in June", t)  # not said compared with what: both are named
    assert "does not say what" in r.text() and "May 2022" in " ".join(r.text().split())


def test_now_can_be_the_latest_month_or_the_last_year():
    t = months([50, 52, 51, 50, 49, 50, 51, 52, 50, 49, 51, 50] * 2 + [50, 51, 53, 54, 56])  # Jan 2020 to May 2022
    r = sc.check_claim("above 55 for the first time since 2020", t)
    assert r.number == "right" and "latest month" in " ".join(r.notes) and "May 2022" in r.text()
    assert sc.check_claim("is now 56", t).number == "right" and sc.check_claim("is at its highest since 2020", t).number == "right"
    assert sc.check_claim("is now 58", t).number == "nearly right" and sc.check_claim("is now 70", t).number == "wrong"
    r = sc.check_claim("is at its lowest since 2018", months([*np.linspace(40, 60, 72), 61, 62], "2016-01"))
    assert r.number == "wrong" and r.to_dict()["end"] == "2021" and "latest month: 62 in Feb 2022" in " ".join(r.text().split())


def test_a_table_of_three_month_figures_is_mentioned_and_not_assumed():
    y = np.random.default_rng(3).normal(50, 25, 40)
    t = months(y)
    r = sc.check_claim(f"was {y[35]:.1f} in the three months to {['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][35 % 12]} 2022", t)
    assert r.number == "wrong" and "already covers 3 months" in " ".join(r.text().split())


def test_rates_name_both_ways_and_the_common_mistakes():
    r = sc.check_claim("rose 3% a year since 2010", GROWS)
    assert r.rate["ends"] == pytest.approx(3) and r.rate["line"] == pytest.approx(3) and "straight line" in r.text()
    r = sc.check_claim("rose 34% a year since 2010", GROWS)
    assert r.number == "wrong" and "over the whole time" in " ".join(r.instead)
    r = sc.check_claim("rose 3.4% a year since 2010", GROWS)
    assert "build on each other" in " ".join(r.instead)


def test_the_biggest_fall_in_numbers_may_not_be_the_biggest_in_percent():
    r = sc.check_claim("the biggest fall on record", {2015: 20, 2016: 10, 2017: 200, 2018: 185})
    assert r.number == "right" and r.record["tops"] == {"number": True, "percent": False} and "but not in percent" in " ".join(r.text().split())
    assert sc.check_claim("the biggest percentage fall on record", {2015: 20, 2016: 10, 2017: 200, 2018: 185}).number in ("right", "wrong")


@pytest.mark.parametrize("text", ["the biggest fall on record", "the first fall in 20 years"])
def test_ordinary_ups_and_downs_of_changes(text):
    """The last of 24 changes that mean nothing is the biggest rise or fall in about 2 of 24 cases."""
    y = np.r_[np.arange(24.0) + np.random.default_rng(5).normal(0, 0.1, 24), 20.0]
    r = sc.check_claim(text, dict(enumerate(y, 2000)))
    assert r.number == "right" and 0 < r.chance < 0.3


def test_left_out_parts_are_shown():
    r = sc.check_claim("up 32% since 2010, despite the rain", Y)
    assert r.number == "right" and 'Left out:    "despite the rain"' in r.text() and r.to_dict()["left_out"] == ["despite the rain"]


def test_divide_by_a_yearly_column_in_a_monthly_table():
    t = months(np.linspace(100, 200, 36))
    r = sc.check_claim("up 95% between January 2020 and November 2022", t, per={2020: 1.0, 2021: 1.5, 2022: 1.9})
    assert r.adjusted and abs(r.adjusted[1]) < 5


SEEN = {2000: 5.0, 2001: 7.0, 2002: 6.0, 2003: 6.5, 2004: 6.4, 2005: 6.6}


@pytest.mark.parametrize("claim, data, because", [
    ("it is the highest since 2000", SEEN, "The record is not right: the value was higher in 2001, at 7."),
    ("a record low", SEEN, "The record is not right: the value was lower in 2000, at 5."),
    ("a record high of 9", {2000: 5, 2001: 7, 2002: 8}, "The record is not right: it is the highest, but at 8."),
    ("rose for the third year in a row", SEEN, "The run is not right: the value did not rise in 2004."),
    ("has not risen since 2000", SEEN, "The claim is not right: the value went up 32%."),
    ("above 6 for the first time since 2000", SEEN, "The claim is not right: the value was at or above 6 before, last in 2004."),
    ("above 9 for the first time", SEEN, "The claim is not right: the value was 6.6 in 2005."),
    ("the first rise since 2000", SEEN, "The claim is not right: there was a rise before, in 2003."),
    ("the first fall since 2000", SEEN, "The claim is not right: there was a fall before, in 2004."),
    ("the first fall since 2002", {2000: 5, 2001: 4, 2002: 5, 2003: 6, 2004: 7}, "The claim is not right: the value did not fall in 2004."),
    ("the biggest rise on record", SEEN, "The record is not right: the rise in 2001 was bigger."),
    ("the biggest fall on record", SEEN, "The record is not right: the value did not fall in 2005."),
    ("rose by a record 50%", {2000: 5, 2001: 6, 2002: 5, 2003: 8}, "The record is not right: the table gives a rise of 60%."),
    ("it was 8 in 2003", SEEN, "The number is not right: the table has 6.5 in 2003."),
])
def test_a_wrong_claim_comes_with_the_reason(claim, data, because):
    report = sc.check_claim(claim, data)
    assert report.number == "wrong"
    assert " ".join(report.text().split("RESULT: ")[1].split("\n\n")[0].split()) == because


def test_runs_of_years_in_a_table_with_months():
    """"The third year in a row in June" compares June with June, and not every month with the one before."""
    pd = pytest.importorskip("pandas")
    t = pd.period_range("2015-01", "2024-06", freq="M")
    s = pd.Series(100 + 2 * (t.year - 2015) + np.where(t.month % 2 == 0, 0.8, 0) + 5 * np.sin(t.month), index=t.to_timestamp())
    for claim in ("rose for the third year in a row in June", "rose for the third year in a row in June 2023", "has risen every year since June 2018",
                  "has risen every year between June 2018 and June 2022"):
        report = sc.check_claim(claim, s)
        assert report.number == "right" and report.series.word == "year", claim
    assert sc.check_claim("fell for the third year in a row in June", s).number == "wrong"
    assert sc.check_claim("rose for the third month in a row in June 2024", s).number == ("right" if (np.diff(s.to_numpy()[-4:]) > 0).all() else "wrong")
    s["2023-06-01"] = 1.0
    report = sc.check_claim("rose for the third year in a row in June", s)
    assert report.number == "wrong" and report.record["breaks"] == ["Jun 2023"]


def test_a_claim_that_starts_after_the_table_ends():
    assert "the table ends in 2005, before 2013" in sc.check_claim("up 5% since 2013", SEEN).text()


def test_a_rate_over_four_years_may_be_that_of_the_line():
    prices = {1999: 76.3, 2000: 76.0, 2001: 78.4, 2002: 77.4}  # 0.48% a year from end to end, 0.73% along the line
    line = 100 * (np.exp(np.polyfit(range(4), np.log(list(prices.values())), 1)[0]) - 1)
    assert sc.check_claim(f"up {line:.1f}% a year between 1999 and 2002", prices).number == "right"
    assert sc.check_claim("up 0.5% a year between 1999 and 2002", prices).number == "right"
    assert sc.check_claim("up 1.4% a year between 1999 and 2002", prices).number == "wrong"
