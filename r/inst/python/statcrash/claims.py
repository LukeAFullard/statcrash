"""Testing a quoted statistic, such as "up 30% since 2015", against the series that it comes from.

Three questions: is the number right, does it depend on the year it starts from, and could ordinary ups and downs give it?
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from . import table as T
from .reading import MONTHS, Claim, NotUnderstood, Stretch, When, _when, read_claim

#: Series without any lasting change: from values that jump about a fixed level (0) to ones that wander off (1) and even keep going for a while.
KINDS = {"steady": (0.0, 0.3, 0.6, 0.8, 0.9), "wandering": (0.0, 0.3, 0.5, 0.7, 0.85), "noisy": (0.3, 0.5, 0.7, 0.85)}
RARE, COMMON = 0.05, 0.2
EXAMPLES = ('Claims that I can read: "up 30% since 2015", "fell from 12 to 9 between 2010 and 2020", "has doubled in the last ten years", '
            '"up 2% a year since 2010", "the highest since 2008", "the biggest fall since 2008", "the first rise in three years", '
            '"has not risen since 1998", "the fifth rise in a row", "12.3 in 2020".')
PER = {"year": 1, "quarter": 4, "month": 12}  # steps in a year


# --------------------------------------------------------------------------- the series
@dataclass
class Series:
    """One value per year, quarter or month. Gaps are nan."""

    name: str
    step: str  # "year", "quarter" or "month"
    first: int  # the first year, or 4 * year + quarter - 1, or 12 * year + month - 1
    y: np.ndarray
    how: str = "mean"
    many: bool = False  # were several values put together for each year?
    partial: tuple | None = None  # (year, months it has, value so far) of an unfinished last year
    late: tuple | None = None  # (year, months it has, usual months) of a first year that starts too late
    every: int = 1  # 12 when only one month of each year is kept
    roll: int = 1  # 3 when each value covers the three months up to this one

    def at(self, k):
        i, r = divmod(k - self.first, self.every)
        return i if r == 0 and 0 <= i < len(self.y) else None

    def label(self, i):
        k = self.first + i * self.every
        if self.step == "year":
            return str(k)
        if self.step == "quarter":
            return f"Q{k % 4 + 1} {k // 4}"
        month = f"{MONTHS[k % 12].capitalize()[:3]} {k // 12}"
        return month if self.roll == 1 else f"year to {month}" if self.roll == 12 else f"{MONTHS[(k - self.roll + 1) % 12].capitalize()[:3]}-{month}"

    @property
    def word(self):
        """What one step is called: every July of a monthly series is a year apart."""
        return "year" if self.every == PER[self.step] else "quarter" if self.every == 3 else self.step

    @property
    def in_year(self):
        """How many steps make a year."""
        return PER[self.step] / self.every

    @property
    def last(self):
        return self.first + (len(self.y) - 1) * self.every


def _moment(v):
    """(year, month or None) of one label such as 2015, "2015/16", "Jan 2015", "2015-01" or "2015 Q1"."""
    if isinstance(v, (int, np.integer)) or isinstance(v, (float, np.floating)) and v == v:
        if not 1000 <= v < 2300:
            raise ValueError(f"{v!r} is not a year")
        return int(v), None if float(v).is_integer() else int((v % 1) * 12) + 1
    s = str(v).strip().lower()
    m = re.fullmatch(r"(\d{4})\s*[-/m ]\s*(0?[1-9]|1[0-2])", s)
    if m and not (len(m[2]) == 2 and int(m[2]) == (int(m[1]) + 1) % 100 and "/" in s):
        return int(m[1]), int(m[2])
    m = re.fullmatch(r"(\d{4})\s*-?\s*q([1-4])", s) or re.fullmatch(r"q([1-4])\s*-?\s*(\d{4})", s)
    if m:
        a, b = int(m[1]), int(m[2])
        return (a, 3 * b - 2) if a > 4 else (b, 3 * a - 2)
    try:
        w = _when(s)
    except (TypeError, ValueError):
        raise ValueError(f"{v!r} is not a date or a year") from None
    return w.year, w.month


def _moments(a):
    """Years and months (0 when there is none) of a column of dates, years or labels."""
    a = np.asarray(a)
    if a.dtype.kind in "OU":
        a = T._dates(a.astype(object))[0]
    if T.is_date(a):
        m = a.astype("M8[M]").astype(int)
        return m // 12 + 1970, m % 12 + 1
    got = [_moment(v) for v in a.tolist()]
    return np.array([g[0] for g in got]), np.array([g[1] or 0 for g in got])


def _numbers(a, name):
    a = np.asarray(a)
    if a.dtype.kind in "iufb":
        return a.astype(float)
    out = []
    for v in a.tolist():
        s = "" if v is None else str(v).strip().replace(",", "").rstrip("%")
        try:
            out.append(float(s) if s and s.lower() not in ("nan", "na", "n/a", "none", "-", "..", "<na>") else math.nan)
        except ValueError:
            extra = " Choose a number for results below a limit first." if s[:1] in "<>" else ""
            raise ValueError(f"the column {name!r} holds {v!r}, which is not a number.{extra}") from None
    return np.array(out)


def _is_time(name, a):
    a = np.asarray(a)
    if T.is_date(a):
        return True
    if not len(a) or a.dtype.kind == "b":
        return False
    if a.dtype.kind in "iuf":
        ok = a[np.isfinite(a.astype(float))]
        return bool(len(ok) and ok.min() >= 1000 and ok.max() < 2300 and np.all(ok == np.round(ok))
                    and re.search(r"year|yr|date|time|period|season|jahr", str(name), re.I))
    try:
        _moments(a)
        return True
    except ValueError:
        return False


def _columns(data, value, time):
    """(name, years, months, values) of whatever the person has: a table, a Series, or a dictionary of years."""
    if isinstance(data, dict) and data and all(np.ndim(v) == 0 for v in data.values()):
        years, months = _moments(list(data))
        return value or "the value", years, months, _numbers(list(data.values()), "value")
    if hasattr(data, "index") and hasattr(data, "to_numpy") and not hasattr(data, "columns"):
        index = data.index.to_timestamp() if hasattr(data.index, "to_timestamp") else data.index
        years, months = _moments(np.asarray(index))
        return value or (str(data.name) if data.name is not None else "the value"), years, months, _numbers(data.to_numpy(), data.name)
    cols = T.names(data)
    wide = {k: int(m[1]) for k in cols if (m := re.fullmatch(r"\s*[Xx]?((?:1[5-9]|20)\d\d)(?: \[YR\d{4}\])?\s*", str(k)))}
    if len(wide) >= 4 and value is None and time is None:  # one column per year
        n = T.n_rows(data)
        if n != 1:
            raise ValueError(f"this table has a column for every year and {n} rows. Name the column that says what each row is with by=")
        got = _numbers([T.column(data, k)[0] for k in wide], "value")
        return "the value", np.array(list(wide.values())), np.zeros(len(wide), int), got
    for k in (value, time):
        if k is not None and k not in cols:
            raise ValueError(f"no column called {k!r}; the table has {', '.join(map(str, cols))}")
    if time is None:
        found = [k for k in cols if k != value and _is_time(k, T.column(data, k))]
        if len(found) != 1:
            raise ValueError("which column holds the time? Name it, for example time='year'" + (f" (candidates: {', '.join(map(str, found))})" if found else ""))
        time = found[0]
    years, months = _moments(T.column(data, time))
    used = {time}
    for k in cols:  # year and month in columns of their own
        if k not in (time, value) and re.fullmatch(r"\s*(?:mo|mon|month)\s*", str(k), re.I) and not months.any():
            m = T.column(data, k)
            if m.dtype.kind in "iuf" and np.all((m >= 1) & (m <= 12)):
                used.add(k)
                months = m.astype(int) if len(set(m.tolist())) > 1 else months
    if value is None:
        rest = [k for k in cols if k not in used and T.column(data, k).dtype.kind in "iuf"]
        if len(rest) != 1:
            raise ValueError("which column holds the numbers? Name it, for example value='"
                             + (f"{rest[0]}' (candidates: {', '.join(map(str, rest))})" if rest else "deaths'"))
        value = rest[0]
    return str(value), years, months, _numbers(T.column(data, value), value)


def _put_together(v, how):
    return {"mean": np.mean, "median": np.median, "sum": np.sum}[how](v)


def _grid_of(k, v, how):
    first, last = int(k.min()), int(k.max())
    y = np.full(last - first + 1, np.nan)
    order = np.argsort(k, kind="stable")
    k, v = k[order], v[order]
    cut = np.flatnonzero(np.diff(k)) + 1
    for i, part in zip(k[np.r_[0, cut]], np.split(v, cut)):
        y[i - first] = _put_together(part, how)
    return first, y


def _yearly(name, years, months, v, how):
    ok = np.isfinite(v)
    years, months, v = years[ok], months[ok], v[ok]
    if not len(v):
        raise ValueError("the table holds no numbers")
    first, y = _grid_of(years, v, how)
    partial = late = None
    many = len(v) > len(set(years.tolist()))
    if months.any():
        kinds = {a: set(months[years == a].tolist()) for a in set(years.tolist())}
        counts = [len(s) for s in kinds.values()]
        usual = np.median(counts)
        start, last = first, first + len(y) - 1

        def cut(year, edge):
            """Do its months stop earlier, or start later, than those of nearly all other years?"""
            rest = [edge(s) for a, s in kinds.items() if a != year]
            return len(kinds[year]) < 0.8 * usual or bool(rest) and np.mean([x <= edge(kinds[year]) for x in rest]) < 0.2

        if how == "sum" and np.mean([n == usual for n in counts]) >= 0.8:  # a total with a month missing is too low
            for a, s in kinds.items():
                if len(s) < usual and a not in (start, last):
                    y[a - start] = np.nan
        if cut(last, max):
            partial = (last, len(kinds[last]), float(y[-1]), int(round(usual)))
            y = y[:-1]
        if len(y) > 2 and cut(start, lambda s: -min(s)):
            late = (start, len(kinds[start]), int(round(usual)))
            first, y = first + 1, y[1:]
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        raise ValueError("the table holds no complete year")
    return Series(name, "year", first, y[: good[-1] + 1], how, many, partial, late)


def _monthly(name, years, months, v, how):
    ok = np.isfinite(v) & (months > 0)
    if not ok.any() or len(set(months[ok].tolist())) < 5:
        return None
    first, y = _grid_of(12 * years[ok] + months[ok] - 1, v[ok], how)
    return Series(name, "month", first, y, how, len(v[ok]) > np.isfinite(y).sum())


def _quarterly(name, years, months, v, how):
    """Quarters from a table with one row for each quarter, or from whole quarters of months."""
    ok = np.isfinite(v) & (months > 0)
    kinds = set(months[ok].tolist())
    if len(kinds) < 3:
        return None
    first, y = _grid_of(4 * years[ok] + (months[ok] - 1) // 3, v[ok], how)
    if len(kinds) > 4:
        month = np.unique(12 * years[ok] + months[ok] - 1)
        have = np.bincount(month // 3 - first, minlength=len(y))
        y[have < 3] = np.nan
    good = np.flatnonzero(np.isfinite(y))
    if not len(good):
        return None
    return Series(name, "quarter", first + int(good[0]), y[good[0]: good[-1] + 1], how, len(kinds) > 4)


def _rolled(s, k, how):
    """Every value becomes the total or average of the ``k`` months up to this one."""
    if len(s.y) < k:
        return None
    y = np.lib.stride_tricks.sliding_window_view(s.y, k)
    y = {"mean": np.mean, "median": np.median, "sum": np.sum}[how](y, axis=1)
    good = np.flatnonzero(np.isfinite(y))
    return replace(s, first=s.first + k - 1, y=y[: good[-1] + 1], roll=k) if len(good) else None


def _season(y, first, p=12):
    """What each month or quarter usually adds, from the distance to the average of the year around it."""
    n, h = len(y), p // 2
    if n < 3 * p:
        return None
    gap = np.full(n, np.nan)
    for i in range(h, n - h):
        around = np.r_[y[i - h] / 2, y[i - h + 1: i + h], y[i + h] / 2]
        gap[i] = y[i] - around.sum() / p
    month = (first + np.arange(n)) % p
    with np.errstate(all="ignore"):
        s = np.array([np.nanmedian(gap[month == m]) if np.isfinite(gap[month == m]).any() else np.nan for m in range(p)])
    return None if np.isnan(s).any() else s - s.mean()


# --------------------------------------------------------------------------- ordinary ups and downs
def _steps(x):
    """Changes from one to the next, their spread, and how much one resembles the one before it."""
    d = np.diff(x, axis=-1)
    c = d - _mean(d)[..., None]
    var = _mean(c * c)
    with np.errstate(all="ignore"):
        r = _mean(c[..., 1:] * c[..., :-1]) / var
    return np.sqrt(var), r


def _mean(a):
    """The mean of each row without its gaps; nan, and no complaint, when nothing is left."""
    with np.errstate(all="ignore"):
        return np.nansum(a, axis=-1) / np.isfinite(a).sum(axis=-1)


def _spread(x, use):
    """How far a series strays from a straight line, in ordinary steps. Large for one that wanders."""
    t = np.flatnonzero(use).astype(float)
    t = (t - t.mean()) / math.sqrt(((t - t.mean()) ** 2).sum())
    z = x[..., use]
    z = z - z.mean(axis=-1, keepdims=True)
    z = z - (z @ t)[..., None] * t
    return np.sqrt((z * z).mean(axis=-1)) / _steps(x)[0]


def _shocks(y, kind, a):
    """The surprises in the series if it is of this kind, as a pool to draw from. One wild year stays possible in the made-up series."""
    use = np.isfinite(y)
    t = np.arange(len(y))
    if kind == "steady":
        x = y - np.polyval(np.polyfit(t[use], y[use], 1), t)
        e = x[1:] - a * x[:-1]
    else:
        d = np.diff(y)
        d = d - np.nanmean(d)
        if kind == "wandering":
            e = d[1:] - a * d[:-1]
        else:
            e, last = np.empty(len(d)), 0.0
            for i, v in enumerate(d):
                last = e[i] = v + a * last if v == v else 0.0
            e = e[np.isfinite(d)]
    e = e[np.isfinite(e)]
    e = e - e.mean()
    return e / e.std() if len(e) > 3 and e.std() > 0 else None


def _made_up(y, runs, rng):
    """Series in which nothing lasting happens, for each kind of ups and downs."""
    n, early = len(y), 30
    for kind, sizes in KINDS.items():
        for a in sizes:
            pool = _shocks(y, kind, a)
            if pool is None:
                continue
            e = (pool[rng.integers(0, len(pool), (n + early, runs))] + 0.2 * rng.standard_normal((n + early, runs))) / math.sqrt(1.04)
            if kind == "noisy":  # wanders, with an error in every single value on top
                x = e.copy()
                x[1:] -= a * e[:-1]
            else:
                x = e
                for i in range(1, n + early):
                    x[i] += a * x[i - 1]
            x = x[early:]
            yield f"{kind} {a:g}", (x if kind == "steady" else np.cumsum(x, axis=0)).T


def _chances(y, tests, seed, drift=0.0, runs=2000):
    """How often series without a lasting change do what this one does: {name: share}.

    ``tests`` maps names to functions of a stack of series, in ordinary steps, that say for each one whether it does. A made-up series counts
    for more when it resembles the real one in two ways that a steady rise cannot change: how much one step resembles the step before it, and
    how far the series strays from a straight line.
    """
    gaps = np.isnan(y)
    if np.isfinite(np.diff(y)).sum() < 5:
        return None
    size, alike = _steps(y)
    if not size > 1e-9 * np.nanmax(np.abs(y)):
        return None
    use = ~gaps
    far, narrow = math.log(max(_spread(y, use), 1e-12)), (0.5 / math.sqrt(use.sum()), 0.1)
    rng, runs = np.random.default_rng([seed, 9]), int(min(runs, max(1000, 8e5 / len(y))))
    total, hits = 0.0, dict.fromkeys(tests, 0.0)
    kept = []
    for _, x in _made_up(y, runs, rng):
        x[:, gaps] = np.nan
        s, r = _steps(x)
        gap = ((np.log(_spread(x, use)) - far) / narrow[1]) ** 2 + (((r - alike) / narrow[0]) ** 2 if alike == alike else 0)
        x = x / s[:, None] + drift / size * np.arange(len(y))
        kept.append((gap, {k: f(x) for k, f in tests.items()}))
    if not kept:
        return None
    least = min(float(g.min()) for g, _ in kept)  # an odd series resembles none of them closely; take the nearest
    for gap, hit in kept:
        w = np.exp(-0.5 * (gap - least) / max(1.0, least))
        total += w.sum()
        for k in tests:
            hits[k] += float(w[hit[k]].sum())
    return {k: (h + 0.5 * RARE / 25) / (total + 0.5 / 25) for k, h in hits.items()}


# --------------------------------------------------------------------------- the number
RIGHT, NEARLY, WRONG, CANNOT = "right", "nearly right", "wrong", "cannot be checked"


def _judge(actual, claimed, step, bound=None, loose=0.1):
    """Is ``actual`` what was claimed? Rounding is allowed for, and words such as "about" and "more than" count."""
    if not math.isfinite(actual):
        return CANNOT
    exact = 0.5 * step * (1 + 1e-9) + 1e-12
    wide = max(exact, loose * abs(claimed))
    if bound == "least":
        return RIGHT if actual >= claimed - exact else NEARLY if actual >= claimed - wide else WRONG
    if bound == "most":
        return RIGHT if actual <= claimed + exact else NEARLY if actual <= claimed + wide else WRONG
    if bound in ("about", "near"):
        exact, wide = wide, 2 * wide
    off = abs(actual - claimed)
    return RIGHT if off <= exact else NEARLY if off <= wide else WRONG


def _amount(a, b, unit, direction):
    """The change from a to b in the unit of the claim, positive in its direction."""
    if unit == "percent":
        return direction * 100 * (b / a - 1) if a > 0 else math.nan
    if unit == "times":
        return (b / a if direction > 0 else a / b) if a > 0 and b > 0 else math.nan
    return direction * (b - a)


def _worst(states):
    order = [RIGHT, NEARLY, WRONG, CANNOT]
    return max(states, key=order.index) if states else RIGHT


# --------------------------------------------------------------------------- the report
@dataclass
class ClaimReport:
    """What the series says about a claim. ``number``, ``start_year`` and ``ups_and_downs`` hold the three answers."""

    claim: Claim
    series: Series
    number: str = CANNOT
    actual: float | None = None  # the change, in the unit of the claim and positive in its direction
    why: str = ""  # why the number cannot be checked
    start: int | None = None  # places in the series
    end: int | None = None
    values: tuple | None = None  # the values at both
    instead: list = field(default_factory=list)  # what would make a wrong number right
    start_year: str | None = None  # "decides", "helps", "hurts", "fits" or None when that does not apply
    around: float | None = None  # the change when the start is the average of the years around it
    line: float | None = None  # the change along a line through all the years
    others: list = field(default_factory=list)  # (label, value, change) for every other start
    ups_and_downs: str | None = None  # "ordinary", "unclear", "unless picked", "more", "too few" or None
    chance: float | None = None  # how often two years differ this much without a lasting change
    one_sided: float | None = None  # the same, counting only a change in the direction of the claim
    line_chance: float | None = None  # how often a line through all years from start to end is this steep
    picked: float | None = None  # the same if the start could be picked to suit
    record: dict = field(default_factory=dict)
    adjusted: tuple | None = None  # (name of the other column, change after dividing by it)
    season: float | None = None  # the part of a change between two months that is there every year
    rate: dict = field(default_factory=dict)  # for "2% a year": the same from first to last, along a line, and simply divided
    other: list = field(default_factory=list)  # (words, state, change) when the claim does not say what it compares with
    later: list = field(default_factory=list)  # what the table shows after the claim was made
    notes: list = field(default_factory=list)
    group: object | None = None  # how it compares with the other regions or groups in the table: see groups.Group

    @property
    def ok(self):
        """Nothing speaks against the claim: right, not made by its start, its season or growth elsewhere, and not common in such a series.
        For one group of many: it is not to be expected among so many either, and the others do not show the same."""
        return (self.number in (RIGHT, NEARLY) and self.start_year not in ("decides", "helps") and self.ups_and_downs != "ordinary"
                and not self.seasonal and not self.turned and (self.group is None or self.group.answer not in ("no", "shared")))

    @property
    def seasonal(self):
        """Is at least half of the change there every year between these two months?"""
        if self.season is None or self.values is None or self.values[0] is None:
            return False
        change = self.values[1] - self.values[0]
        return bool(self.season * change > 0 and abs(self.season) >= 0.5 * abs(change))

    @property
    def turned(self):
        """Does the change go the other way, or nearly vanish, after dividing by what else grew?"""
        if self.adjusted is None or self.values[0] is None or self.values[0] <= 0:
            return False
        before, after = 100 * (self.values[1] / self.values[0] - 1), self.adjusted[1]
        return bool(math.isfinite(after) and before and after / before < 0.25)

    def text(self):
        from .claims_report import claim_text

        return claim_text(self)

    __str__ = text

    def __repr__(self):
        return self.text()

    def chart(self):
        """The claim in a picture. A notebook shows it; ``.save("claim.svg")`` writes it to a file."""
        from .chart import claim_chart

        return claim_chart(self)

    def save(self, path):
        """Write the whole report as a page ("claim.html"), or only its chart ("claim.svg", or "claim.png" and "claim.pdf" with matplotlib)."""
        from .chart import save_claim

        return save_claim(self, path)

    def _repr_html_(self):  # what a notebook shows
        from html import escape

        return f"<pre>{escape(self.text())}</pre>\n{self.chart().svg()}"

    def to_dict(self):
        from .claims_report import claim_dict

        return claim_dict(self)


def _key(w, step, last=False):
    if isinstance(w, Stretch):
        return w.last * PER[step] + PER[step] - 1
    month = w.month or (12 if last else 1)
    return w.year if step == "year" else 4 * w.year + (month - 1) // 3 if step == "quarter" else 12 * w.year + month - 1


def _known(said, years, months):
    """Which rows were there when the claim was made?"""
    if said is None:
        return np.ones(len(years), bool)
    limit = _moment(said) if not isinstance(said, When) else (said.year, said.month)
    return (years < limit[0]) | (years == limit[0]) & ((months <= (limit[1] or 12)) | (months == 0))


def check_claim(claim, data, value=None, time=None, *, by=None, group=None, how="mean", per=None, said=None, seed=0):
    """Test a quoted statistic against the series that it comes from.

    >>> import statcrash as sc
    >>> print(sc.check_claim("up 30% since 2012", table, value="extent"))   # doctest: +SKIP

    Parameters
    ----------
    claim : a sentence with one claim, such as "up 30% since 2015", "has halved between 2000 and 2020", "up 2% a year since 2010",
        "the highest since 2008", "the biggest fall on record", "has not risen since 1998" or "the fifth rise in a row". The report says how
        it was read.
    data : the public series: a table with a column for the time and one for the numbers, a pandas Series, or ``{year: number}``.
    value, time : names of the two columns. Worked out when there is only one candidate.
    by : for a table with many regions, schools, products and so on: the column that says which. The claim is checked for the one that it
        names, and the report says whether that one stands out among all of them, or may have been picked. Use ``by="columns"`` when every
        region has a column of its own.
    group : the one that the claim is about, if the sentence does not name it as the table does.
    how : "mean", "median" or "sum": how several numbers from one year are put together.
    per : a column to divide by, such as the population or a price index, or a series of its own.
    said : the year in which the claim was made. Later numbers are not held against it, but the report mentions them.
    seed : for the made-up series that show what ordinary ups and downs can do.

    Returns
    -------
    ClaimReport
    """
    from . import groups

    if how not in ("mean", "median", "sum"):
        raise ValueError("how must be 'mean', 'median' or 'sum'")
    if by is not None or group is not None or groups._several(data):
        return groups.check_group(claim, data, value, time, by, group, how, per, said, seed)
    try:
        c = claim if isinstance(claim, Claim) else read_claim(claim)
    except NotUnderstood as e:
        raise NotUnderstood(f"I cannot read this claim with certainty: {e}.\n{EXAMPLES}") from None
    name, years, months, v = _columns(data, value, time)
    raw = (years, months, v)
    later = None
    if said is not None:
        keep = _known(said, years, months)
        if not keep.any():
            raise ValueError(f"the table starts after {said}")
        later = None if keep.all() else _yearly(name, years, months, v, how)
        years, months, v = years[keep], months[keep], v[keep]
    table, options = (name, years, months, v), _options(c, months[np.isfinite(v)])
    reps = [_check(o, table, how, seed, quick=True) for o, _ in options]
    order = [RIGHT, NEARLY, WRONG, CANNOT]
    best = min(range(len(reps)), key=lambda i: order.index(reps[i].number))
    whole = _whole_rows([o for o, _ in options])  # not what the sentence leaves open, but what the table may be: worth a word, no more
    fits = [_check(o, table, how, seed, quick=True) for o in whole] if reps[best].number != RIGHT else []
    if reps[best].number == CANNOT and any(r.number != CANNOT for r in fits):
        k = min(range(len(fits)), key=lambda i: order.index(fits[i].number))
        rep, best = _check(whole[k], table, how, seed), 0
        rep.notes.append(f"This takes each row of the table as {c.end.span} months already, up to the month that is named.")
    else:
        rep = _check(options[best][0], table, how, seed)
        if any(r.number == RIGHT for r in fits):
            rep.instead.append(f"It is right if each row of the table already covers {c.end.span} months")
    rep.other = [(words, r.number, r.values, r.series.label(r.start)) for i, ((_, words), r) in enumerate(zip(options, reps))
                 if i != best and r.number != CANNOT and r.start is not None and (c.open or best)]
    if best and not c.open:
        rep.notes.insert(0, f"It fits if {options[best][1]}, so that is how it was read.")
    elif not c.open and rep.number == WRONG and len(options) > 1 and options[1][0].over in ("month", "quarter") and not c.over:
        r = reps[1]
        if r.number != CANNOT:
            rep.notes.append(f"The same goes for the latest {options[1][0].over}: {_plain_number(r.values[1])} in {r.series.label(r.end)}.")
    c, s = rep.claim, rep.series
    if per is not None and c.kind in ("change", "flat"):
        _adjust(rep, data, per, value, time, how, raw)
    if later is not None and s.step == "year" and later.last > s.last:
        y = later.y[s.last + 1 - later.first:]
        rep.later = [(str(s.last + 1 + i), float(x)) for i, x in enumerate(y) if x == x]
    return rep


def _plain_number(v):
    return f"{v:,.4g}" if abs(v) < 1e4 else f"{v:,.0f}"


def _options(c, months):
    """The ways in which a claim can be meant when it leaves something open, the first one first: (claim, words)."""
    e, out = c.end, [(c, f"the {c.back[1]} before" if c.back else "")]
    if c.open and c.back and c.back[1] != "year":
        out.append((replace(c, back=(1, "year")), f"the same {c.back[1]} a year earlier"))
    if isinstance(e, When) and e.month and e.span == 1 and c.kind == "change" and c.back in ((1, "year"), (12, "month")) and re.search(
            r"\b(?:year|months),? (?:up )?to\b", c.text, re.I):
        out.append((replace(c, end=replace(e, span=12), back=(1, "year")), "the twelve months up to that month are compared with the twelve before them"))
    kinds = len(set(months.tolist()) - {0})
    dated = any(isinstance(w, When) and w.month for w in (c.start, c.end))
    if kinds > 2 and c.kind in ("record", "first", "level") and c.end is None and not c.over and not dated and (not c.back or c.back[1] == "year"):
        step = "month" if kinds > 4 else "quarter"  # "is at its highest since 2008": the last whole year, or the latest month?
        words = f"the latest {step} is compared with the {step}s before it" if c.kind != "level" else f"the latest {step} is meant and not the last whole year"
        out.append((replace(c, over=step), words))
    return out


def _whole_rows(claims):
    """The same claims for a table in which each row covers three or twelve months already."""
    out = []
    for c in claims:
        if isinstance(c.end, When) and c.end.span > 1:
            back = (3 * c.back[0], "month") if c.back and c.back[1] == "quarter" else c.back
            start = replace(c.start, span=1) if isinstance(c.start, When) else c.start
            out.append(replace(c, end=replace(c.end, span=1), start=start, back=back))
    return out


def _grain(c, months):
    """(year, quarter or month, months in each value): what the claim is about."""
    dates = [w for w in (c.start, c.end) if isinstance(w, When) and w.month]
    units = {c.over} | ({c.back[1]} if c.back else set())
    if dates:
        spans = {w.span for w in dates}
        if spans == {3} and all(w.month % 3 == 0 for w in dates) and "month" not in units:
            return "quarter", 1
        return "month", max(spans)
    if "month" in units:
        return "month", 1
    if "quarter" in units:
        return "quarter", 1
    if c.kind == "run" and c.back and c.back[1] is None:  # "the third rise in a row": one row after another
        kinds = len(set(months.tolist()) - {0})
        return ("month" if kinds > 4 else "quarter" if kinds > 2 else "year"), 1
    return "year", 1


def _check(c, table, how, seed, quick=False):
    """The report for one way to read the claim. ``quick`` stops when it is known whether the number is right."""
    name, years, months, v = table
    grain, roll = _grain(c, months)
    if c.kind == "run" and c.back and c.back[1] is None:
        c = replace(c, back=(c.run, grain))
    s = {"year": _yearly, "quarter": _quarterly, "month": _monthly}[grain](name, years, months, v, how)
    if s is not None and roll > 1:
        s = _rolled(s, roll, how)
    if s is None:
        s = _yearly(name, years, months, v, how)
        only = set(months[np.isfinite(v)].tolist())
        dates = [w for w in (c.start, c.end) if isinstance(w, When)]
        if len(only) == 1 and only != {0} and all(w.month in only for w in dates if w.month) and (not c.back or c.back[1] == "year" or c.back == (12, "month")):
            c = replace(c, back=(1, "year") if c.back == (12, "month") else c.back,  # one row for each year up to June
                        start=replace(c.start, month=None, span=1) if isinstance(c.start, When) else c.start,
                        end=replace(c.end, month=None, span=1, year=c.end.year or s.last) if c.end else None)
            grain, roll = "year", 1
        else:
            return ClaimReport(c, s, why=f"the claim is about {grain}s, and the table has none")
    rep = ClaimReport(c, s)
    if s.partial and c.end is None and grain == "year":
        rep.notes.append(f"{s.partial[0]} is not finished in this table ({s.partial[1]} of {s.partial[3]} months), so {s.label(len(s.y) - 1)} is the last year "
                         "used. Comparing an unfinished year with whole ones is a common mistake.")
    word = {"mean": "average", "median": "median", "sum": "total"}[how]
    if s.many and grain == "year":
        rep.notes.append(f"Each year is the {word} of its {'months or days' if months.any() else 'rows'} in the table." + (
            "" if months.any() else " If the rows are different places or groups, name their column with by=."))
    elif s.many and grain == "quarter":
        rep.notes.append(f"Each quarter is the {word} of its three months.")
    elif roll > 1:
        rep.notes.append(f"Each value is the {word} of {roll} months, up to the month that is named.")
    _shares(rep)
    if not _places(rep):
        return rep
    if c.began and s.first / PER[s.step] > c.began + 1 and c.start == "first":
        rep.notes.append(f"Records began in {c.began} according to the claim, and this table starts in {s.label(0)}.")
    {"level": lambda: _level(rep), "record": lambda: (_record if c.of == "value" else _record_change)(rep, seed, quick), "run": lambda: _run(rep, seed, quick),
     "first": lambda: _first(rep, seed, quick)}.get(c.kind, lambda: _changed(rep, seed, (years, months, v, how, grain != "year"), quick))()
    return rep


def _shares(rep):
    """A table with 0.042 and a claim with 4.2% mean the same."""
    c, s = rep.claim, rep.series
    if not (c.percent or c.unit == "points"):
        return
    said = [abs(x) for x in ((c.level,) if c.level is not None else c.values or (c.amount,)) if x is not None]
    top = np.nanmax(np.abs(s.y))
    if said and top <= 1 and max(said) > 1.5 * top:
        rep.series = replace(s, y=100 * s.y)
        rep.notes.append("The table holds shares, so 0.05 is taken as 5%.")


def _places(rep):
    """Find the start and the end of the claim in the series."""
    c, s = rep.claim, rep.series
    per = PER[s.step]
    if c.end is not None:
        end = c.end
        if end.year is None:  # "in June": the last June in the table
            k = _key(replace(end, year=2000), s.step, True) - 2000 * per
            end = replace(end, year=(s.last - k) // per)
            rep.record["last"] = True
        k = _key(end, s.step, True)
        e = s.at(k)
        if e is None or not np.isfinite(s.y[e]):
            inside = s.first <= k <= s.last
            unfinished = s.partial and k == s.partial[0]
            rep.why = (f"{end} is not finished in the table" if unfinished else f"the table has no number for {end}" if inside else
                       f"the table runs from {s.label(0)} to {s.label(len(s.y) - 1)}, and the claim ends in {end}")
            return False
    else:
        e = len(s.y) - 1
    rep.end = e
    if c.kind == "level":
        rep.values = (None, float(s.y[e]))
        return True
    looks_back = c.kind in ("record", "run", "first")
    if c.start == "first":
        b = int(np.flatnonzero(np.isfinite(s.y))[0])
    elif c.start is not None:
        start = c.start
        if isinstance(start, When) and start.year is None:  # "since March": the last one before the end
            k = _key(replace(start, year=2000), s.step) - 2000 * per
            start = replace(start, year=(s.first + e - 1 - k) // per)
        k = _key(start, s.step, c.kind in ("record", "first"))
        b = s.at(k)
        if b is None and s.late and isinstance(start, When) and start.year == s.late[0]:
            rep.why = f"{start} is not complete in the table: it has {s.late[1]} of {s.late[2]} months"
            return False
        if b is None and looks_back and k < s.first:
            rep.why = f"the table starts in {s.label(0)}, after {start}"
            return False
    else:
        n, what = c.back
        b = e - round(n * per / PER[what])
    if b is None or b < 0 or (not looks_back and not np.isfinite(s.y[b])):
        first = start if c.start not in (None, "first") else None
        rep.why = (f"the table has no number for {first}" if first and s.first <= _key(first, s.step) <= s.last else
                   f"the table ends in {s.label(e)}, before {first}" if first and _key(first, s.step) > s.last else
                   f"the table starts in {s.label(0)}" + (f", after {first}" if first else f", and {c.back[0]} {c.back[1]}s before {s.label(e)} is earlier"))
        return False
    if b >= e:
        rep.why = f"nothing has happened yet: the table ends in {s.label(e)}"
        return False
    if per > 1 and ((e - b) % per == 0 and c.kind in ("change", "flat") or c.same_month):  # the same month every year: no season to worry about
        _thin(rep, per, b, e)
    elif c.kind == "run" and c.over and per > PER[c.over]:  # "for the third year in a row in June": June against June
        _thin(rep, per // PER[c.over], b, e)
    elif s.roll > 1 and (e - b) % s.roll == 0 and c.kind in ("change", "flat"):  # periods that do not overlap
        _thin(rep, s.roll, b, e)
    else:
        rep.start, rep.end = int(b), int(e)
    s = rep.series
    rep.values = (float(s.y[rep.start]), float(s.y[rep.end]))
    return True


def _thin(rep, every, b, e):
    """Keep one month of every year, or one of every three months."""
    s = rep.series
    keep = np.arange(e % every, len(s.y), every)
    rep.series = replace(s, first=s.first + int(keep[0]), y=s.y[keep], partial=None, every=every)
    rep.start, rep.end = max(0, -(-(b - int(keep[0])) // every)), (e - int(keep[0])) // every


def _level(rep):
    c = rep.claim
    rep.actual = rep.values[1]
    rep.number = _judge(rep.actual, c.level, c.step, c.bound, loose=0.05)


def _changed(rep, seed, raw, quick=False):
    c, s, b = rep.claim, rep.series, rep.start
    first, last = rep.values
    d = c.direction or (1 if last >= first else -1)
    unit = c.unit or ("points" if c.percent else "percent" if np.nanmin(s.y) > 0 else "number")
    if c.kind == "flat":
        _flat(rep, d, unit, seed, quick)
        return
    rep.actual = _amount(first, last, unit, d)
    if unit in ("percent", "times") and first <= 0 or not math.isfinite(rep.actual):
        low = (first, s.label(b)) if first <= 0 else (last, s.label(rep.end))
        rep.why = f"{s.name} was {low[0]:g} in {low[1]}, and a percentage or a multiple of a number that is not above zero means nothing"
        return
    states = []
    if c.every:
        states.append(_rate(rep, d, unit))
    elif c.amount is not None:
        states.append(_judge(rep.actual, c.amount, c.step if unit != "times" else 0.1 * c.amount, c.bound))
    if c.also:
        states.append(_judge(_amount(first, last, c.also[1], d), c.also[0], c.also[2], c.bound))
    if c.values:
        wanted = ((c.values[0], first, c.step, None), (c.values[1], last, c.level_step if c.values[0] is None else c.step, c.end_bound))
        states += [_judge(x, w, st, bound, loose=0.05) for w, x, st, bound in wanted if w is not None]
    states.append(RIGHT if d * (last - first) > 0 else WRONG)
    rep.number = _worst(states)
    if quick:
        return
    if rep.number != RIGHT:
        _what_instead(rep, d, unit, raw)
    if d * (last - first) > 0:
        plain = _without_season(rep)
        _other_starts(rep, d, unit, plain)
        _luck(rep, seed, plain)


def _rate(rep, d, unit):
    """A change per year: from the first to the last value, or along a straight line through all of them. Both are in use, so either may fit."""
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    n, what = c.every
    steps = n * s.in_year / PER[what]  # steps in "a year" or "a decade"
    times = (e - b) / steps
    first, last = rep.values
    x = np.arange(b, e + 1)
    good = np.isfinite(s.y[x])
    if unit == "percent":
        ends = d * 100 * ((last / first) ** (1 / times) - 1) if last > 0 else math.nan
        level = np.log(s.y[x][good]) if np.nanmin(s.y[x]) > 0 else None
        line = d * 100 * (math.exp(np.polyfit(x[good], level, 1)[0] * steps) - 1) if level is not None and good.sum() >= 4 else None  # with three, it is the same as from end to end
    else:
        ends = d * (last - first) / times
        line = d * float(np.polyfit(x[good], s.y[x][good], 1)[0]) * steps if good.sum() >= 4 else None
    simple = d * _amount(first, last, unit, 1) / times
    rep.rate = {"ends": ends, "line": line, "simple": simple, "times": times}
    rep.actual = ends
    states = [_judge(v, c.amount, c.step, c.bound) for v in (ends, line) if v is not None]
    return min(states, key=[RIGHT, NEARLY, WRONG, CANNOT].index)


def _without_season(rep):
    """The series without what every year shows, if the claim compares two different months."""
    s = rep.series
    season = _season(s.y, s.first, PER[s.step]) if s.word == s.step != "year" and s.roll == 1 else None
    if season is None:
        return s.y
    k = s.first + np.arange(len(s.y))
    rep.season = float(season[k[rep.end] % len(season)] - season[k[rep.start] % len(season)])
    return s.y - season[k % len(season)]


def _what_instead(rep, d, unit, raw):
    """What would make a number right that is not: another reading, a common slip, or another year."""
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    first, last = rep.values
    step = c.step if unit != "times" else 0.1 * (c.amount or 1)

    def fits(a, z, direction=d, how=unit):
        if c.amount is not None:
            return _judge(_amount(a, z, how, direction), c.amount, step, c.bound) == RIGHT
        if c.values and c.values[0] is not None:
            return all(_judge(x, w, c.step) == RIGHT for x, w in zip((a, z), c.values))
        return False

    if c.every:
        fit = {k: v is not None and _judge(v, c.amount, c.step, c.bound) == RIGHT for k, v in (("simple", rep.rate["simple"]), ("total", rep.rate["simple"] * rep.rate["times"]))}
        if fit["total"]:
            rep.instead.append(f"It is right as the change over the whole time, and not for each {c.every[1] if c.every[0] == 1 else f'{c.every[0]} {c.every[1]}s'}")
        elif fit["simple"] and unit == "percent":
            rep.instead.append("It is right if the whole change is simply divided by the years, but percentages build on each other")
        return
    out = [f"It is right if {text}" for text, a, z in _readings(rep, raw) if fits(a, z)]
    if c.amount is not None:
        if fits(first, last, -d):
            out.append(f"The size is right, but it {'fell' if d > 0 else 'rose'}")
        if unit == "percent" and fits(first, last, d, "points"):
            out.append("It is right in percentage points, which is not the same as percent")
        if unit == "points" and first > 0 and fits(first, last, d, "percent"):
            out.append("It is right in percent, which is not the same as percentage points")
        if unit == "percent" and last > 0 and _judge(d * 100 * (last - first) / last, c.amount, c.step, c.bound) == RIGHT:
            out.append(f"It is right as a share of the last value ({s.label(e)}), but a change is a share of the first one")
        if unit == "percent" and d > 0 and first > 0 and _judge(100 * last / first, c.amount, c.step, c.bound) == RIGHT:
            out.append(f"It went up to {c.amount:g}% of what it was, which is a rise of {c.amount - 100:g}%")
        if unit == "times" and d > 0 and first > 0 and _judge(last / first - 1, c.amount, step, c.bound) == RIGHT:
            out.append(f"It rose by {c.amount:g} times the first value, which makes it {c.amount + 1:g} times as much")
    if not out:
        if c.end is None and e - 1 > b and np.isfinite(s.y[e - 1]) and fits(first, s.y[e - 1]):
            out.append(f"It was right for {s.label(e - 1)}, but there is a newer number")
        ok = [i for i in range(e) if 0 < abs(i - b) <= max(5, s.in_year) and np.isfinite(s.y[i]) and fits(s.y[i], last)]
        near = sorted(ok, key=lambda i: abs(i - b))[:3]
        if near:
            out.append(f"It would be right for a start in {' or '.join(s.label(i) for i in sorted(near))}")
    rep.instead = out[:2]


def _readings(rep, raw):
    """Other ways to compare two years when the table has months."""
    years, months, v, how, monthly = raw
    s = rep.series
    if monthly or not months.any() or s.step != "year":
        return
    a, z = s.first + rep.start, s.first + rep.end
    m = _monthly(s.name, years, months, v, how)
    if m is not None:
        def value(year, month):
            i = m.at(12 * year + month - 1)
            return m.y[i] if i is not None and np.isfinite(m.y[i]) else None
        newest = m.last
        pairs = [((a, 1), (z, 12)), ((a, 12), (z, 12)), ((a, 1), (z, 1))]
        if rep.claim.end is None:
            pairs += [((a, newest % 12 + 1), (newest // 12, newest % 12 + 1)), ((a, 1), (newest // 12, newest % 12 + 1))]
            pairs += [((newest // 12 - (z - a), newest % 12 + 1), (newest // 12, newest % 12 + 1))]
        for p, q in dict.fromkeys(pairs):
            x, w = value(*p), value(*q)
            if x is not None and w is not None and p != q:
                yield f"you compare {MONTHS[p[1] - 1].capitalize()} {p[0]} with {MONTHS[q[1] - 1].capitalize()} {q[0]}", x, w
    if s.partial and rep.claim.end is None:
        yield (f"you compare {a} with {s.partial[0]}, which is not finished ({s.partial[1]} of {s.partial[3]} months)", rep.values[0], s.partial[2])
    for other in ("sum", "mean"):
        if other != how and s.many:
            t = _yearly(s.name, years, months, v, other)
            i, j = t.at(a), t.at(z)
            if i is not None and j is not None:
                yield f"you use the {({'sum': 'total', 'mean': 'average'}).get(other, other)} of each year", t.y[i], t.y[j]


def _other_starts(rep, d, unit, plain=None):
    """How the change depends on the year it is counted from."""
    s, b, e, last = rep.series, rep.start, rep.end, rep.values[1]
    y = s.y
    unit = "percent" if unit == "times" else unit
    rep.others = [(s.label(i), float(y[i]), float(_amount(y[i], last, unit, 1))) for i in range(e) if np.isfinite(y[i])]
    y = y if plain is None else plain
    last = y[e]
    claimed = _amount(y[b], last, unit, d)
    if e - b < 2 and rep.claim.back:  # "last year" is nobody's choice of start, but was it a special year?
        steps = np.abs(np.diff(_logs(y[: e + 1])))
        seen = steps[-1]
        steps = steps[:-1][np.isfinite(steps[:-1])]
        rep.others, rep.record["usual"] = [], (int(np.sum(steps >= seen * (1 - 1e-9))), len(steps))
        return
    p = int(s.in_year)
    wide = next((h for h in ((p, p // 2, p // 4) if p > 1 else (2, 1)) if h and b - h >= 0 and b + h < e and np.isfinite(y[b - h: b + h + 1]).all()), 0)
    near = np.arange(b - wide, b + wide + 1)
    if not wide:  # nothing in between yet: only the years before the start are left to compare with
        near = np.arange(b - max(3, p), b)
    if near[0] >= 0 and np.isfinite(y[near]).all():
        rep.around = float(_amount(y[near].mean(), last, unit, d))
        rep.record["around"] = (s.label(near[0]), s.label(near[-1]))
        ratio = _amount(y[near[near != b]].mean(), last, unit, d) / claimed if claimed > 0 else 1.0  # is it out of line with its neighbours?
        rep.start_year = "decides" if ratio <= 0.2 else "helps" if ratio < 0.6 else "hurts" if ratio > 1.6 else "fits"
    x = np.arange(b, e + 1)
    good = np.isfinite(y[x])
    if good.sum() >= 5:
        slope, level = np.polyfit(x[good] - b, y[x][good], 1)
        rep.line = float(_amount(level, level + slope * (e - b), unit, d)) if unit != "percent" or level > 0 else None
    if e - 1 > b + 1 and np.isfinite(y[e - 1]):
        rep.record["earlier"] = (s.label(e - 1), float(_amount(y[b], y[e - 1], unit, 1)))


def _logs(y):
    ok = y[np.isfinite(y)]
    return np.log(y) if ok.min() > 0 else y


def _luck(rep, seed, y):
    """How often a series in which nothing lasting happens shows a change as large as this one."""
    c, b, e = rep.claim, rep.start, rep.end
    y = _logs(y[: e + 1] if c.end is None else y)
    d = c.direction or (1 if y[e] >= y[b] else -1)
    size = _steps(y)[0]
    size = size if size > 0 else math.nan
    seen = abs(y[e] - y[b]) / size
    chosen = c.start is not None  # "since 2012" can be picked to suit, "in the last year" hardly
    tests = {"two": lambda x: np.abs(x[:, e] - x[:, b]) >= seen}
    if c.kind == "change" and c.direction:  # only a rise (or fall) this large; the verdict keeps both ways, as the direction may be picked after the fact
        moved = d * (y[e] - y[b]) / size
        tests["one"] = lambda x: d * (x[:, e] - x[:, b]) >= moved
    if chosen and c.end is None:
        tests["two picked"] = lambda x: np.nanmax(np.abs(x[:, [e]] - x[:, :e]), axis=1) >= seen
    elif chosen:
        tests["two picked"] = lambda x: np.nanmax(x, axis=1) - np.nanmin(x, axis=1) >= seen
    use = np.isfinite(y)
    if e - b >= 5 and use[b: e + 1].sum() >= 5:
        w = _slopes(use, [(b, e)])
        steep = max(0.0, float(d * (np.where(use, y, 0) @ w)[0]) / size)
        tests["line"] = lambda x: np.abs(np.where(use, x, 0) @ w)[:, 0] >= steep
        if chosen:
            starts = np.unique(np.linspace(0, e - 5, 60).astype(int)) if c.end is None else np.unique(np.linspace(0, len(y) - 6, 16).astype(int))
            ends = [e] if c.end is None else np.unique(np.linspace(5, len(y) - 1, 16).astype(int))
            many = _slopes(use, [(b, e)] + [(int(i), int(j)) for i in starts for j in ends if j - i >= 5 and use[i: j + 1].sum() >= 5])
            tests["line picked"] = lambda x: np.abs(np.where(use, x, 0) @ many).max(axis=1) >= steep
    _sum_up(rep, y, tests, seed)


def _slopes(use, stretches):
    """Weights that turn a series into the change along a straight line through each stretch."""
    w = np.zeros((len(use), len(stretches)))
    for k, (i, j) in enumerate(stretches):
        t = np.flatnonzero(use[i: j + 1]).astype(float)
        c = t - t.mean()
        w[i + t.astype(int), k] = c / (c @ c) * (j - i)
    return w


def _sum_up(rep, y, tests, seed, drift=0.0):
    got = _chances(y, tests, seed, drift)
    if got is None:
        rep.ups_and_downs = "too few"
        return
    rep.chance, rep.line_chance, rep.one_sided = got["two"], got.get("line"), got.get("one")
    rep.picked = got.get("line picked", got.get("two picked"))
    _verdict(rep, rep.line_chance if rep.line_chance is not None else rep.chance)


def _verdict(rep, p):
    top = p if rep.picked is None else max(p, rep.picked)
    if rep.start_year in ("decides", "helps"):  # a start that stands out may have been picked
        p = top
    rep.ups_and_downs = "more" if top <= RARE else "unless picked" if p <= RARE else "ordinary" if p > COMMON else "unclear"


def _flat(rep, d, unit, seed, quick=False):
    """No rise since 1998: does the series really stand still, and would it if an earlier rise went on?"""
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    first, last = rep.values
    size = np.nan_to_num(_steps(s.y[: e + 1])[0])
    before = s.y[: b + 1]
    good = np.isfinite(before)
    slope = float(np.polyfit(np.flatnonzero(good), before[good], 1)[0]) if good.sum() >= 8 else None
    if not c.direction and slope is not None:
        d = 1 if slope > 0 else -1
    moved = d * (last - first)
    rep.actual = float(_amount(first, last, unit, d))
    still = abs(last - first) if not c.direction else moved
    rep.number = RIGHT if still <= 0.25 * size else NEARLY if still <= size else WRONG
    rep.record.update(slope=slope, direction=d, size=float(size))
    if c.level is not None:  # "unchanged at 4.2%"
        if all(_judge(x, c.level, c.step) == RIGHT for x in rep.values):
            rep.number = RIGHT
        rep.number = _worst([rep.number, _judge(last, c.level, c.step, c.bound, loose=0.05)])
    if quick:
        return
    _other_starts(rep, d, unit)
    if not rep.others:  # from one step to the next: nothing to say about a stretch
        rep.start_year = None
        return
    rep.start_year = None
    ups = [x[2] * d > 0 for x in rep.others if x[0] != s.label(b)]
    near = [d * (last - s.y[i]) for i in range(max(0, b - 3), min(e, b + 4)) if i != b and np.isfinite(s.y[i])]
    if near:
        still_near = np.mean([x <= size for x in near])
        rep.start_year = "fits" if still_near >= 0.6 else "decides" if still_near <= 0.34 else "helps"
        rep.record["moved"] = (sum(ups), len(ups))
    if slope is not None and slope * d > 0 and rep.number != WRONG and size > 0:
        want = moved / size
        tests = {"two": lambda x: d * (x[:, e] - x[:, b]) <= want,
                 "picked": lambda x: (d * (x[:, [e]] - x[:, : max(1, b + 1)]) <= want).any(axis=1)}
        got = _chances(s.y[: e + 1], tests, seed, slope)
        if got:
            rep.chance, rep.picked = got["two"], got["picked"]
            _verdict(rep, rep.chance)


def _record(rep, seed, quick=False):
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    y, last = s.y, rep.values[1]
    if c.start == "first":
        begin = b
    elif c.start is not None:  # "since 2008": all the years after 2008
        begin = b + 1
    else:  # "in 20 years": the last 20
        begin = b + 1
    window = y[begin:e]
    window = window[np.isfinite(window)]
    if not len(window):
        rep.why = "there is nothing to compare it with"
        return
    high, low = last >= window.max(), last <= window.min()
    d = c.direction or (1 if high else -1 if low else 0)
    if not d:
        d = 1 if np.mean(window < last) >= 0.5 else -1
    states = [RIGHT if (high if d > 0 else low) else WRONG]
    if c.level is not None:
        states.append(_judge(last, c.level, c.step, c.bound, loose=0.05))
    rep.number = _worst(states)
    beaten = [i for i in range(e) if np.isfinite(y[i]) and d * (y[i] - last) > 0]
    best = begin + int(np.nanargmax(d * y[begin:e]))
    rep.record.update(direction=d, n=len(window), since=s.label(beaten[-1]) if beaten else None, best=(s.label(best), float(y[best])),
                      rank=1 + int(np.sum(d * window > d * last)), size=float(_steps(y[: e + 1])[0]))
    rep.actual = last
    if states[0] == RIGHT and not quick:
        def extreme(x):
            w = x[:, begin:e]
            return (x[:, e] >= np.nanmax(w, axis=1)) | (x[:, e] <= np.nanmin(w, axis=1))

        _sum_up(rep, y[: e + 1], {"two": extreme}, seed)


def _record_change(rep, seed, quick=False):
    """The biggest fall since 2008: the last change against all the changes before it, in numbers and in percent."""
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    lag = _lag(rep)
    begin = max(lag, b + 1 if c.start != "first" else b)
    move, share = _moves(s.y, lag)
    if e < lag or not np.isfinite(move[e]) or not np.isfinite(move[begin:e]).any():
        rep.why = "the table has no change to compare it with"
        return
    d = c.direction or (1 if move[e] >= 0 else -1)
    ways = {"number": move, "percent": share} if share is not None else {"number": move}
    if c.unit in ("percent", "points", "number"):
        only = "percent" if c.unit == "percent" else "number"
        ways = {only: ways[only]} if only in ways else ways
    tops, found = {}, {}
    for k, m in ways.items():
        window = d * m[begin:e]
        mine = d * m[e]
        tops[k] = bool(mine > 0 and (mine <= np.nanmin(window) if c.gentle else mine >= np.nanmax(window)))
        i = begin + int(np.nanargmin(window) if c.gentle else np.nanargmax(window))
        found[k] = {"now": float(m[e]), "best": (s.label(i), float(m[i])), "rank": 1 + int(np.nansum(window < mine if c.gentle else window > mine)), "n": int(np.isfinite(window).sum())}
    main = next((k for k in tops if tops[k]), "percent" if "percent" in ways and share is not None else next(iter(ways)))
    states = [RIGHT if any(tops.values()) else WRONG]
    if c.amount is not None:
        states.append(_judge(d * (share if c.unit == "percent" and share is not None else move)[e], c.amount, c.step, c.bound))
    if c.values:
        ends = zip((s.y[e - lag], s.y[e]), c.values, (None, c.end_bound))
        states += [_judge(x, w, c.level_step, bound, loose=0.05) for x, w, bound in ends if w is not None]
    rep.number = _worst(states)
    rep.actual = found[main]["now"]
    rep.values = (float(s.y[e - lag]), float(s.y[e]))
    rep.record.update(direction=d, lag=lag, unit=main, tops=tops, found=found, **{"before": s.label(e - lag)})
    if states[0] == RIGHT and not quick:
        def extreme(x):
            m = x[:, lag:] - x[:, :-lag]
            now, then = m[:, e - lag], m[:, begin - lag: e - lag]
            return (now > np.nanmax(then, axis=1)) | (now < np.nanmin(then, axis=1))

        _sum_up(rep, s.y[: e + 1], {"two": extreme}, seed)


def _lag(rep):
    """Steps in "the biggest annual fall": one, unless a table with months is asked for years."""
    return max(1, round(PER[rep.series.step] / PER[rep.claim.over] / rep.series.every)) if rep.claim.over else 1


def _moves(y, lag):
    """Changes over ``lag`` steps, as numbers and in percent."""
    move = np.full(len(y), np.nan)
    move[lag:] = y[lag:] - y[:-lag]
    share = None
    if np.nanmin(y) > 0:
        share = np.full(len(y), np.nan)
        share[lag:] = 100 * (y[lag:] / y[:-lag] - 1)
    return move, share


def _first(rep, seed, quick=False):
    """The first rise since 2019, or above 6% for the first time in three years."""
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    y, d = s.y, c.direction
    if c.level is not None:
        beyond = d * (y - c.level) >= -1e-9 * max(1.0, abs(c.level))
        begin = b + 1 if c.start != "first" else b
        states = [RIGHT if beyond[e] and not beyond[begin:e].any() else WRONG]
        if not beyond[e] and d * (y[e] - c.level) >= -0.5 * c.step and not (d * (y[begin:e] - y[e]) >= 0).any():
            states = [NEARLY]  # 5.98 for "hits 6%"
        lag = 0
    else:
        lag = _lag(rep)
        move, _ = _moves(y, lag)
        begin = max(lag, b + 1 if c.start != "first" else b)
        beyond = d * move > 0
        if e < lag or not np.isfinite(move[e]) or not np.isfinite(move[begin:e]).any():
            rep.why = "the table has no change to compare it with"
            return
        states = [RIGHT if beyond[e] and not beyond[begin:e].any() else WRONG]
        rep.values = (float(y[e - lag]), float(y[e]))
        rep.record["before"] = s.label(e - lag)
    if c.values:
        states += [_judge(y[e], c.values[1], c.level_step if c.values[0] is None else c.step, c.end_bound, loose=0.05)] if c.values[1] is not None else []
        states += [_judge(rep.values[0], c.values[0], c.step, loose=0.05)] if c.values[0] is not None else []
    if c.amount is not None and lag:
        states.append(_judge(_amount(*rep.values, c.unit, d), c.amount, c.step, c.bound))
    rep.number = _worst(states)
    rep.actual = float(y[e])
    others = [i for i in range(begin, e) if beyond[i]]
    earlier = [i for i in range(max(lag, 0), begin) if beyond[i]]
    rep.record.update(direction=d, lag=lag, now=bool(beyond[e]), others=[s.label(i) for i in others], since=s.label(earlier[-1]) if earlier else None, n=e - begin)
    if states[0] == RIGHT and lag and not quick:
        def first(x):
            m = x[:, lag:] - x[:, :-lag]
            now, then = m[:, e - lag], m[:, begin - lag: e - lag]
            return (now > 0) & ~(then > 0).any(axis=1) | (now < 0) & ~(then < 0).any(axis=1)

        _sum_up(rep, y[: e + 1], {"two": first}, seed)


def _run(rep, seed, quick=False):
    c, s, b, e = rep.claim, rep.series, rep.start, rep.end
    steps = np.diff(s.y[b: e + 1])
    d = c.direction or (1 if np.nansum(np.sign(steps)) >= 0 else -1)
    rep.number = CANNOT if np.isnan(steps).any() else RIGHT if np.all(d * steps > 0) else WRONG
    if rep.number == CANNOT:
        rep.why = "the table has a gap in these years"
        return
    k = 0
    while e - k > 0 and d * (s.y[e - k] - s.y[e - k - 1]) > 0:
        k += 1
    rep.actual = float(k)
    rep.record.update(direction=d, run=k, breaks=[s.label(b + 1 + int(i)) for i in np.flatnonzero(d * steps <= 0)])
    if rep.number == RIGHT and not quick:
        _sum_up(rep, s.y[: e + 1], {"two": lambda x: (lambda q: (q > 0).all(axis=1) | (q < 0).all(axis=1))(np.diff(x[:, b: e + 1], axis=1))}, seed)


def _adjust(rep, data, per, value, time, how, raw):
    """The same change after dividing by the population, prices or whatever else grew too."""
    s = rep.series
    if rep.start is None or rep.end is None or rep.number == CANNOT:
        return
    if isinstance(per, str) and hasattr(data, "keys"):
        label, py, pm, pv = _columns(data, per, time)
    else:
        label, py, pm, pv = _columns(per, None, None)
    dates = [s.first + i * s.every for i in (rep.start, rep.end)]
    p = {"year": _yearly, "quarter": _quarterly, "month": _monthly}[s.step](label, py, pm, pv, "mean")
    if p is not None and s.roll > 1:
        p = _rolled(p, s.roll, "mean")
    if p is None:  # one number for each year is enough for something that changes slowly
        p, dates = _yearly(label, py, pm, pv, "mean"), [k // PER[s.step] for k in dates]
        rep.notes.append(f"{label} has one number for each year, and both dates use the number of their year.")
    i, j = map(p.at, dates)
    if i is None or j is None or not (np.isfinite(p.y[[i, j]]).all() and p.y[i] > 0 and p.y[j] > 0):
        rep.notes.append(f"{label} has no number for both dates, so nothing was divided by it.")
        return
    a, z = rep.values[0] / p.y[i], rep.values[1] / p.y[j]
    rep.adjusted = (label, float(100 * (z / a - 1)) if a > 0 else math.nan, float(100 * (p.y[j] / p.y[i] - 1)))
    c = rep.claim
    if rep.number not in (WRONG, NEARLY) or c.unit != "percent" or c.amount is None or not a > 0 or not z > 0:
        return
    change = c.direction * 100 * ((z / a) ** (1 / rep.rate["times"]) - 1) if c.every and rep.rate else _amount(a, z, "percent", c.direction)
    if _judge(change, c.amount, c.step, c.bound) == RIGHT:
        rep.instead.insert(0, f"It is right after dividing by {label}")


__all__ = ["check_claim", "read_claim", "Claim", "ClaimReport", "NotUnderstood"]
