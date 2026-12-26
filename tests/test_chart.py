"""The chart of a claim: it shows the numbers of the table, says what the report says, and its words can be read."""
import json
import re
import runpy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import statcrash as sc
from statcrash.chart import BLUE, FAINT, LINE, SOFT, _ticks

pd = pytest.importorskip("pandas")
ROOT = Path(__file__).parent.parent
ICE = pd.read_csv(ROOT / "examples" / "sea_ice.csv")
STATES = pd.read_csv(ROOT / "examples" / "state_income.csv")
SINCE = "Arctic sea ice is up more than 30% since 2012"
MAINE = "Household income in Maine is up 42% since 2015"


def words(chart):
    return [i[3] for i in chart.items if i[0] == "text"]


def lines(chart, color, dash=False, width=None):
    return [np.array(i[1]) for i in chart.items if i[0] == "line" and i[2] == color and i[4] == dash and (width is None or i[3] == width) and len(i[1]) > 2]


def straight(a, b):
    """Is one a straight-line function of the other, as pixels are of numbers?"""
    return abs(np.corrcoef(a, b)[0, 1]) > 1 - 1e-9


def tidy(chart):
    ET.fromstring(chart.svg())  # well-formed
    for i, a in enumerate(chart.boxes):
        assert a[0] >= 0 and a[2] <= chart.width and a[1] >= 0 and a[3] <= chart.height, "words outside the picture"
        for b in chart.boxes[:i]:
            assert min(a[2], b[2]) - max(a[0], b[0]) <= 1 or min(a[3], b[3]) - max(a[1], b[1]) <= 1, "words on top of each other"


def monthly(n=60, start="2019-01", seed=1):
    y = 100 + np.cumsum(np.random.default_rng(seed).normal(0, 2, n))
    return pd.Series(y, index=pd.period_range(start, periods=n, freq="M").to_timestamp(), name="price <index> & more")


TWO = pd.DataFrame({"year": np.repeat(np.arange(2005, 2025), 2), "sex": ["men", "women"] * 20, "rate": np.tile([60.0, 50.0], 20) + np.repeat(np.arange(20), 2) * np.tile([0.1, 0.7], 20)})
MANY = [
    (SINCE, ICE, {}), (SINCE, ICE, {"said": 2013}), (MAINE, STATES, {"by": "state"}), ("Arctic sea ice in 2020 was the lowest since 2012", ICE, {}),
    ("The biggest fall in sea ice on record was in 2012", ICE, {}), ("Arctic sea ice has risen for the second year in a row", ICE, {}),
    ("Arctic sea ice has risen for the ninth year in a row", ICE, {}), ("Household income in Ohio was 85,150 in 2025", STATES, {"by": "state"}),
    ("Arctic sea ice has not fallen since 2007", ICE, {}), ("Arctic sea ice is up 5% since 1950", ICE, {}), ("up 32% since 2010", {2010: 50, 2015: 58, 2020: 66}, {}),
    ("The first rise since 2015 was in 2021", ICE, {}), ("Arctic sea ice was below 4 for the first time in 2020", ICE, {}),
    ("Prices are at a record high", monthly(), {}), ("Prices rose 5% in the year to June", monthly(), {}), ("Prices were up 3% in March 2020 since January 2020", monthly(20), {}),
    ("The rate among women is up 25% since 2010", TWO, {"by": "sex", "value": "rate"}), ("No change since 2010", {y: 5.0 for y in range(2005, 2021)}, {}),
    ("up since 2000", {2000: 1e-7, 2001: 2e-7}, {}), ("up since 2000", {2000: 1e13, 2001: 2e13}, {}), ("has halved since 2000", {2000: -4.0, 2001: 3.0, 2002: -8.0}, {}),
    ("the lowest on record", {2000: 1.0, 2001: 1.0 + 1e-15}, {}), ("it was 5 in 2020", {2020: 5.0}, {}),
]


@pytest.mark.parametrize("claim, data, options", MANY, ids=[f"{i}" for i in range(len(MANY))])
def test_every_kind_of_claim_has_a_tidy_chart_with_the_result_as_its_headline(claim, data, options):
    report = sc.check_claim(claim, data, **options)
    chart = report.chart()
    tidy(chart)
    result = " ".join(report.text().split("RESULT: ")[1].split("\n\n")[0].split())
    assert chart.about == result
    big = [i for i in chart.items if i[0] == "text" and i[4] == 17]
    assert " ".join(i[3] for i in big) == result and all(i[7] for i in big)  # the result, not the claim, is what stands out
    assert all(i[4] < 17 for i in chart.items if i[0] == "text" and i not in big)
    assert "nan" not in chart.svg() and "inf" not in chart.svg().replace("information", "")


def test_the_lines_are_the_numbers_of_the_table():
    chart = sc.check_claim(SINCE, ICE).chart()
    y, t = ICE.extent.to_numpy(), ICE.year.to_numpy()
    grey, blue = lines(chart, LINE)[0], lines(chart, BLUE)[0]
    assert len(grey) == len(y) and straight(grey[:, 1], y) and straight(grey[:, 0], t)
    assert len(blue) == 15 and np.allclose(blue, grey[t >= 2012])  # the stretch of the claim, on the same scale
    assert {"2012: 3.57", "2026: 4.81, up 35%", "average of 2010 to 2014", "the stretch in the claim"} <= set(words(chart))
    level = next(np.array(i[1]) for i in chart.items if i[0] == "line" and i[2] == SOFT and i[4] and i[3] == 1.5 and i[1][0][1] > 150)
    slope = np.polyfit(y, grey[:, 1], 1)
    assert level[0, 1] == pytest.approx(np.polyval(slope, y[(t >= 2010) & (t <= 2014)].mean()), abs=1e-6)
    dots = [i[1:3] for i in chart.items if i[0] == "dot"]
    assert np.allclose(sorted(dots), [blue[0], blue[-1]])  # the start and the end of the claim


def test_all_regions_are_there():
    report = sc.check_claim(MAINE, STATES, by="state")
    chart = report.chart()
    table = STATES[STATES.year >= 2015].pivot(index="year", columns="state", values="income")
    change = 100 * (table / table.iloc[0] - 1)
    others, blue = lines(chart, FAINT, width=1.0), lines(chart, BLUE)[-1]
    assert len(others) == 50 and straight(blue[:, 1], change["Maine"])
    scale = np.polyfit(change["Maine"], blue[:, 1], 1)
    drawn = np.sort([p[-1, 1] for p in others])
    assert np.allclose(drawn, np.sort(np.polyval(scale, change.drop(columns="Maine").iloc[-1])))
    mean = lines(chart, SOFT, dash=True)[-1]
    assert mean[-1, 1] == pytest.approx(np.polyval(scale, 100 * (table.mean(axis=1).iloc[-1] / table.mean(axis=1).iloc[0] - 1)))
    assert {"Maine: up 42%", "average: up 18%", "the 50 other states", "average of all 51"} <= set(words(chart))
    assert f"<title>Ohio: up {change['Ohio'].iloc[-1]:.0f}%</title>" in chart.svg()  # for the pointer
    assert "lines" not in report.to_dict()["group"] and json.dumps(report.to_dict())


def test_one_wild_region_does_not_flatten_the_others():
    rng = np.random.default_rng(1)
    data = {f"Place {k}": {2000 + i: float(v) for i, v in enumerate(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 20))))} for k in range(1, 41)}
    data["Place 9"][2010] = 20_000.0
    now = data["Place 3"][2019] / data["Place 3"][2000] - 1
    chart = sc.check_claim(f"Crime in Place 3 is {'up' if now > 0 else 'down'} {abs(now):.0%} since 2000", data).chart()
    assert "1 group goes beyond the edge of the chart." in words(chart)
    assert np.ptp(np.concatenate([p[:, 1] for p in lines(chart, FAINT)])) > 100
    tidy(chart)


def test_very_many_regions():
    rng = np.random.default_rng(2)
    data = {f"Place {k}": {2000 + i: float(v) for i, v in enumerate(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 12))))} for k in range(1, 401)}
    now = data["Place 3"][2011] / data["Place 3"][2000] - 1
    chart = sc.check_claim(f"Crime in Place 3 is {'up' if now > 0 else 'down'} {abs(now):.0%} since 2000", data).chart()
    assert "150 of the 399 other groups" in words(chart) and len(chart.svg()) < 200_000


def test_changes_are_bars():
    chart = sc.check_claim("The biggest fall in sea ice on record was in 2012", ICE).chart()
    bars = [i for i in chart.items if i[0] == "bar"]
    y = ICE.extent.to_numpy()
    assert len(bars) == len(y) - 1 and straight([b[3] for b in bars], y[1:] / y[:-1])
    assert [i for i, b in enumerate(bars) if b[5] == BLUE] == [int(np.flatnonzero(ICE.year == 2012)[0]) - 1]
    assert {"2012: down 22%", "2007: down 27%"} <= set(words(chart))


def test_a_wrong_claim_has_its_counterexample_marked():
    jobs = {2000: 5.0, 2001: 6.5, 2002: 5.5, 2003: 5.0, 2004: 6.2}
    assert "2001: 6.5%" in words(sc.check_claim("Unemployment is above 6% for the first time since 2000", jobs).chart())
    assert "2003: 5" in words(sc.check_claim("It rose for the third year in a row", {2001: 5, 2002: 6, 2003: 5, 2004: 7}).chart())
    assert "2001: 6.5" in words(sc.check_claim("It is the highest since 2000", jobs).chart())


def test_missing_years_are_dashed():
    chart = sc.check_claim(SINCE, ICE[~ICE.year.isin([1990, 1991, 2003])]).chart()
    dashed = [i for i in chart.items if i[0] == "line" and i[2] == LINE and i[4]]
    assert len(dashed) == 2 and len(lines(chart, LINE)) == 3


def test_scale():
    for low, high in ((0, 1), (0, 0.0003), (-5, 7), (1e6, 3e7), (99.5, 100.5), (0, 1e13), (3, 3)):
        ticks, step = _ticks(low, high)
        assert 1 <= len(ticks) <= 7 and step > 0
        assert all(low - 1e-9 * step <= t <= max(high, low + 1) + 1e-9 * step for t in ticks)
    assert "The scale does not start at zero." in words(sc.check_claim("up since 2000", {2000: 100, 2001: 104, 2002: 103}).chart())
    assert "The scale does not start at zero." not in words(sc.check_claim(SINCE, ICE).chart())


def test_one_month_of_every_year_is_named():
    assert "Price <index> & more, each Jun" in words(sc.check_claim("Prices rose 5% in the year to June", monthly()).chart())


def test_files(tmp_path):
    report = sc.check_claim("Prices are at a record high", monthly())
    page = report.save(tmp_path / "claim.html").read_text(encoding="utf-8")
    assert "<svg" in page and "price &lt;index&gt; &amp; more" in page and "A FAIR WAY TO SAY IT" in page and "<index>" not in page
    assert report.save(str(tmp_path / "claim.svg")).read_text(encoding="utf-8") == report.chart().svg()
    assert report.save(tmp_path / "claim.txt").read_text(encoding="utf-8") == report.text() + "\n"
    for name in ("claim.docx", "claim"):
        with pytest.raises(ValueError, match="Use .html"):
            report.save(tmp_path / name)
    with pytest.raises(ValueError, match="Use .svg"):
        report.chart().save(tmp_path / "claim.html")


def test_pictures_with_matplotlib(tmp_path):
    pytest.importorskip("matplotlib")
    for k, (claim, data, options) in enumerate(MANY[:6]):
        chart = sc.check_claim(claim, data, **options).chart()
        png = chart.save(tmp_path / f"{k}.png").read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert int.from_bytes(png[16:20], "big") == round(2 * chart.width) and abs(int.from_bytes(png[20:24], "big") - 2 * chart.height) <= 1
    assert chart.save(tmp_path / "x.pdf").read_bytes()[:5] == b"%PDF-"


def test_without_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    report = sc.check_claim(SINCE, ICE)
    report.save(tmp_path / "x.svg")
    with pytest.raises(ImportError, match="pip install matplotlib"):
        report.save(tmp_path / "x.png")


def test_notebooks():
    report = sc.check_claim(SINCE, ICE)
    assert "<svg" in report._repr_html_() and "&quot;Arctic" in report._repr_html_()
    assert report.chart()._repr_svg_().startswith("<svg") and "claim.svg" in str(report.chart())


def test_the_pictures_in_the_guides_are_up_to_date():
    made = runpy.run_path(str(ROOT / "docs" / "images" / "make.py"))["pictures"]()
    for name, chart in made.items():
        kept = (ROOT / "docs" / "images" / name).read_text(encoding="utf-8")
        text = r"<(?:text|title|desc)[^>]*>([^<]*)<"
        assert re.findall(text, kept) == re.findall(text, chart.svg()), "run: python docs/images/make.py"
