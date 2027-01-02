"""Working on somebody's real table: what moves together, a fair way to scramble it, and planting a change.

A table is a pandas DataFrame or a dict of equally long arrays. pandas is never imported here: whatever is needed
from it is reached through the table itself.
"""

from __future__ import annotations

import math
import re

import numpy as np

PARTS = {"year": "Y", "month": "M", "day": "D"}
#: Dates written as text: 2024-03-05, 5/3/2024 or 05.03.2024, perhaps with a time.
DATE = re.compile(
    r"\s*(?:(\d{4})([-/.])(\d{1,2})\2(\d{1,2})|(\d{1,2})([-/.])(\d{1,2})\6(\d{4}))"
    r"(?:[T ]+(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?\s*([AaPp][Mm])?Z?)?\s*$"
)
#: Share of rows that must agree with their block's usual label for the label to count as the block's own.
AGREE = 0.9


# --------------------------------------------------------------------------- columns
def names(data):
    return list(data.columns) if hasattr(data, "columns") else list(data)


def n_rows(data):
    return len(data) if hasattr(data, "columns") else len(next(iter(data.values())))


def column(data, key):
    """One column as a plain array. Dates lose their time zone but keep the local clock."""
    s = data[key]
    dtype = getattr(s, "dtype", None)
    if getattr(dtype, "tz", None) is not None:
        return np.asarray(s.dt.tz_localize(None))
    if hasattr(dtype, "na_value") and getattr(dtype, "kind", "O") in "iuf":  # pandas types that allow gaps
        return s.to_numpy(dtype=float, na_value=np.nan) if s.isna().any() else s.to_numpy(dtype=dtype.numpy_dtype)
    a = np.asarray(s)
    return a if a.dtype.kind not in "OU" else _dates(a)[0]


def _dates(a):
    """Dates written as text, or as date objects, turned into dates: (dates, day first?, sure?). Otherwise ``a`` itself."""
    first = next((v for v in a if not _gap(v)), None)
    try:
        if hasattr(first, "isoformat"):
            return np.array([np.datetime64("NaT") if _gap(v) else v for v in a.tolist()], "M8[us]"), True, True
        if not isinstance(first, str) or not DATE.match(first):
            return a, True, True
        found = [None if _gap(v) else DATE.match(v) for v in a.tolist()]
        parts = [(int(m[5]), int(m[7])) for m in found if m and m[5]]
        day_first = not any(b > 12 for _, b in parts)
        sure = not parts or any(x > 12 or b > 12 for x, b in parts)
        out = []
        for m, v in zip(found, a.tolist()):
            if m is None:
                if not _gap(v):
                    return a, True, True
                out.append("NaT")
                continue
            year, month, day = (m[1], m[3], m[4]) if m[1] else (m[8], m[7], m[5]) if day_first else (m[8], m[5], m[7])
            hour = int(m[9] or 0) % (12 if m[12] else 24) + 12 * (m[12] or "").lower().startswith("p")
            out.append(f"{year}-{int(month):02d}-{int(day):02d}T{hour:02d}:{m[10] or '00'}:{m[11] or '00'}")
        return np.array(out, "M8[us]"), day_first, sure
    except (TypeError, ValueError):                                      # such as 31 February
        return a, True, True


def unsure_dates(data):
    """Columns in which 3/4/2024 could be either 3 April or 4 March, because no value settles it."""
    return [k for k in names(data) if not _dates(np.asarray(data[k]))[2]]


def settled(data, keys):
    """Stop if it matters whether the day or the month comes first and no value can tell."""
    for k in unsure_dates(data):
        if k in keys:
            raise ValueError(
                f"the dates in {k!r} could be day/month or month/day, for example {next(iter(data[k]))!r}. Turn them into "
                f"dates first: table[{k!r}] = pd.to_datetime(table[{k!r}], dayfirst=True), or False"
            )


def _as_written(a, dates):
    """New dates in the way the old ones were written."""
    first = next(v for v in a.tolist() if not _gap(v))
    if not isinstance(first, str):
        return dates.astype("M8[us]" if hasattr(first, "hour") else "M8[D]").astype(object)
    day_first, out = _dates(a)[1], np.empty(len(a), object)
    for i, (v, d) in enumerate(zip(a.tolist(), dates.astype("M8[D]").astype(object))):
        m = DATE.match(v)
        order = ((1, d.year), (3, d.month), (4, d.day)) if m[1] else (
            (5, d.day if day_first else d.month), (7, d.month if day_first else d.day), (8, d.year))
        for g, x in reversed(order):
            v = v[: m.start(g)] + str(x).zfill(len(m[g])) + v[m.end(g):]
        out[i] = v
    return out


def like(data, key, value):
    """``value`` in the form the column has in the table: time zone, dates as text, whole numbers, True and False."""
    s = data[key]
    if value.dtype.kind == "M" and np.asarray(s).dtype.kind in "OU" and getattr(getattr(s, "dtype", None), "tz", None) is None:
        out = _as_written(np.asarray(s), value)
        return type(s)(out, index=s.index).astype(s.dtype) if hasattr(s, "array") else out
    tz = getattr(getattr(s, "dtype", None), "tz", None)
    if tz is not None:
        return type(s)(value, index=s.index).dt.tz_localize(
            tz, ambiguous=np.zeros(len(value), bool), nonexistent="shift_forward"
        )
    old = column(data, key).dtype
    if old.kind in "iub" and value.dtype.kind == "f" and np.all(value == np.round(value)):
        return value.astype(old)
    return value


def taken(data, key, idx):
    """Rows ``idx`` of one column, keeping a pandas type such as categorical."""
    s = data[key]
    return s.array.take(idx) if hasattr(s, "array") else np.asarray(s)[idx]


def with_columns(data, new, order=None):
    """A private copy with some columns replaced or added, and then the rows put in ``order``."""
    if hasattr(data, "columns"):
        out = data.copy()
        for k, v in new.items():
            out[k] = v
        if order is not None:
            out = out.iloc[order]
            out.index = data.index
        return out
    out = {k: np.array(v) for k, v in {**data, **new}.items()}
    return out if order is None else {k: v[order] for k, v in out.items()}


def is_date(a):
    return a.dtype.kind == "M"


def is_number(a):
    return a.dtype.kind in "iuf"


def codes(a):
    """Whole numbers 0, 1, ... for the distinct values, and those values in sorted order where they can be sorted."""
    a = np.asarray(a)
    if a.dtype.kind != "O":
        levels, c = np.unique(a, return_inverse=True)
        return c.reshape(-1), list(levels)
    seen = {}
    c = np.array([seen.setdefault(v, len(seen)) for v in a.tolist()], dtype=int)
    try:
        ordered = sorted(seen)
    except TypeError:
        return c, list(seen)
    place = {v: i for i, v in enumerate(ordered)}
    return np.array([place[v] for v in seen], dtype=int)[c], ordered


def shuffled(values, base, rng):
    """``values`` with single rows trading places inside each value of ``base``."""
    if np.all(base == base[0]):
        return np.asarray(values)[rng.permutation(len(base))]
    order = np.argsort(base, kind="stable")
    out = np.array(values)
    out[order] = out[np.lexsort((rng.random(len(base)), base))]
    return out


def _gap(v):
    try:
        return v is None or bool(v != v)
    except TypeError:  # pandas.NA refuses to be true or false
        return True


def missing(a):
    if a.dtype.kind == "f":
        return np.isnan(a)
    if is_date(a):
        return np.isnat(a)
    if a.dtype.kind == "O":
        return np.array([_gap(v) for v in a.tolist()], dtype=bool)
    return np.zeros(len(a), dtype=bool)


def years(a):
    """The calendar year of dates, or of numbers that look like years (2014 or 2014.37); otherwise None."""
    if is_date(a):
        return None if missing(a).any() else a.astype("M8[Y]").astype(int) + 1970
    if is_number(a) and len(a) and np.isfinite(a).all() and a.min() >= 1500 and a.max() < 2200:
        y = np.floor(a).astype(int)
        return y if len(np.unique(y)) > 1 else None
    return None


def date_parts(data):
    """Blocks a calendar offers: {"year": codes, ...}. Empty unless exactly one column holds dates."""
    d = [k for k in names(data) if is_date(column(data, k)) and not missing(column(data, k)).any()]
    if len(d) != 1:
        return {}
    a = column(data, d[0])
    return {p: codes(a.astype(f"M8[{u}]").astype(int))[0] for p, u in PARTS.items()}


def same_partition(a, b):
    """Do two sets of codes split the rows in the same way?"""
    return len(np.unique(a)) == len(np.unique(b)) == len(np.unique(np.stack([a, b]), axis=1).T)


def block_codes(data, key):
    """Turn ``keep_together`` (a column, several columns, "year", or one id per row) into block codes and words."""
    n, cols = n_rows(data), names(data)
    if key is None:
        return np.arange(n), "single rows"

    def one(k):
        a = np.asarray(data[k]) if np.asarray(data[k]).dtype.kind in "OU" else column(data, k)
        if missing(a).any():
            raise ValueError(f"column {k!r} has missing values, so it cannot say which rows belong together")
        return codes(a)[0]

    if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) and k in cols for k in key):
        return codes(np.unique(np.stack([one(k) for k in key]), axis=1, return_inverse=True)[1].reshape(-1))[
            0
        ], "blocks with the same " + " and ".join(key)
    if isinstance(key, str):
        if key in cols:
            return one(key), f"blocks with the same {key}"
        parts = date_parts(data)
        if key in parts:
            if key != "year":
                settled(data, [k for k in cols if is_date(column(data, k))])
            return parts[key], f"whole {key}s"
        if key in PARTS:
            dates = [k for k in cols if is_date(column(data, k))]
            raise ValueError(
                f"keep_together={key!r} needs a column called {key!r} or exactly one column of dates without gaps, but "
                + (f"{' and '.join(map(repr, dates))} hold{'s' * (len(dates) == 1)} dates" if dates else "no column holds dates "
                   "that can be read. If you use pandas, turn yours into dates first: table[\"when\"] = pd.to_datetime(table[\"when\"])")
            )
        raise ValueError(
            f"no column called {key!r}. The table has: {', '.join(map(str, cols))}"
            + (". From the dates I can also use: year, month, day" if parts else "")
        )
    a = np.asarray(key)
    if a.shape != (n,):
        raise ValueError(f"keep_together must name a column or give one value for each of the {n} rows")
    return codes(a)[0], "the blocks you gave"


def ranks(x):
    """Ranks from 1, ties averaged."""
    x = np.asarray(x, float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    return (end - (cnt - 1) / 2)[inv.reshape(-1)]


# --------------------------------------------------------------------------- scrambling
class Scramble:
    """A way to break the link between ``no_effect`` and everything else, while blocks of rows stay whole.

    ``kind`` says what happens:

    * ``labels``: every block has one value of ``no_effect``; blocks exchange their values;
    * ``calendar``: ``no_effect`` is time and the blocks are calendar years; whole years change places;
    * ``swap``: groups are compared inside blocks; each block's group names are exchanged as a unit;
    * ``pieces``: a measured quantity varies inside blocks; its blocks are put back in another order.
    """

    def __init__(self, data, no_effect, blocks, words="", within=None, outcome=None):
        self.data, self.cols, self.words, self._read = data, list(no_effect), words, {}
        self.n = n_rows(data)
        self.main = self.cols[0]
        a = column(data, self.main)
        self.strata = np.zeros(self.n, int) if within is None else codes(within)[0]
        k = self.strata.max() + 1  # a year at two sites is two blocks once sites are kept apart
        self.block = codes(codes(blocks)[0] * k + self.strata)[0]
        self.n_blocks = int(self.block.max()) + 1
        self.first = np.full(self.n_blocks, -1)  # first row of every block
        self.first[self.block[::-1]] = np.arange(self.n)[::-1]
        self.stratum = self.strata[self.first]  # stratum of every block
        lab, levels = codes(a)
        self.lab, self.levels, self.levels_ranked = lab, levels, a.dtype.kind in "iufbM"
        self.numeric = (is_number(a) and len(levels) > 2) or is_date(a)
        self.also = [
            c for c in names(data) if c not in self.cols and c != outcome and self._same(a, lab, column(data, c))
        ]
        pair, count = np.unique(self.block * len(levels) + lab, return_counts=True)
        order = np.lexsort((count, pair // len(levels)))
        last = np.flatnonzero(np.append(np.diff(pair[order] // len(levels)), 1))
        self.usual = pair[order][last] % len(levels)  # the commonest value in every block
        self.agreement = float(np.mean(self.usual[self.block] == lab))
        y = years(a)
        self.year = y
        self.rows = np.split(np.argsort(self.block, kind="stable"), np.cumsum(np.bincount(self.block))[:-1])
        if y is not None and same_partition(self.block, codes(y * k + self.strata)[0]):
            self.kind = "calendar"
        elif self.agreement >= AGREE:
            self.kind = "labels"
            hit = np.flatnonzero(lab == self.usual[self.block])
            self.source = np.full(self.n_blocks, -1)  # a row that carries the block's usual value
            self.source[self.block[hit][::-1]] = hit[::-1]
        elif not self.numeric or len(levels) <= 6:
            self.kind = "swap"
        else:
            self.kind = "pieces"
        # Other columns that hold the same year (2014, 2014.37, or a second date) must follow.
        timed = (
            []
            if y is None
            else [
                c
                for c in names(data)
                if c not in self.cols
                and c != outcome
                and years(column(data, c)) is not None
                and np.array_equal(years(column(data, c)), y)
            ]
        )
        self.also = timed if self.kind == "calendar" else self.also + [c for c in timed if c not in self.also]
        self.sorted = None
        if self.numeric:
            key = a.astype("i8") if is_date(a) else a
            if np.all(np.diff(key) >= 0):
                self.sorted = "all"
            elif within is not None and np.all((np.diff(self.strata) != 0) | (np.diff(key) >= 0)):
                self.sorted = "within"
        if self.log10_count() < math.log10(2) - 1e-9:
            raise ValueError(
                f"nothing to scramble: {self.main!r} cannot be rearranged when {self.words or 'the blocks'} "
                + ("stay whole" if within is None else "stay whole inside each group given by within=")
            )

    @staticmethod
    def _same(a, lab, b):
        """Is column ``b`` column ``a`` in other words: a copy, a recoding, or a rising or falling function of it?"""
        if missing(b).any():
            return False
        cb, lb = codes(b)
        if len(lb) != int(lab.max()) + 1 or not same_partition(lab, cb):
            return False
        if len(lb) <= max(2, len(a) / 2):
            return True
        if b.dtype.kind not in "iufM":
            return False
        r = np.corrcoef(lab, cb)[0, 1]
        return abs(r) > 1 - 1e-9

    def log10_count(self):
        """How many different arrangements there are, as a power of ten."""

        def logf(k):
            return math.lgamma(k + 1) / math.log(10)

        total = 0.0
        for s in np.unique(self.stratum):
            b = np.flatnonzero(self.stratum == s)
            if self.kind == "labels":
                total += logf(len(b)) - sum(logf(c) for c in np.bincount(self.usual[b]))
            elif self.kind == "swap":
                for i in b:
                    k = len(np.unique(self.lab[self.rows[i]]))
                    total += logf(max(k, 2) if len(self.levels) == 2 else k)
            else:
                total += logf(len(b))
        return total

    def _permuted(self, rng):
        to = np.arange(self.n_blocks)
        for s in np.unique(self.stratum):
            b = np.flatnonzero(self.stratum == s)
            to[b] = b[rng.permutation(len(b))]
        return to

    @property
    def base(self):
        """Codes of the rows among which single rows could trade places if blocks did not matter."""
        return self.block if self.kind == "swap" else self.strata

    def draw(self, rng, table=None):
        """One scrambled copy of the table (or of ``table``, the same rows with other values in other columns)."""
        cols = self.cols + self.also
        if self.kind == "calendar":
            to = self.year[self.first][self._permuted(rng)][self.block]
            self._read = self._read or {k: column(self.data, k) for k in cols}
            new = {k: like(self.data, k, self._shift(self._read[k], to - self.year)) for k in cols}
        else:
            if self.kind == "labels":
                idx = self.source[self._permuted(rng)][self.block]
            elif self.kind == "swap":
                idx = self._swap(rng)
            else:
                idx = np.empty(self.n, int)
                for s in np.unique(self.stratum):
                    b = np.flatnonzero(self.stratum == s)
                    idx[np.concatenate([self.rows[i] for i in b])] = np.concatenate(
                        [self.rows[i] for i in rng.permutation(b)]
                    )
            new = {k: taken(self.data, k, idx) for k in cols}
        order = None
        if self.sorted:  # the analysis may rely on the rows being in time order
            key = (
                column(new, self.main)
                if not hasattr(new[self.main], "tz")
                else np.asarray(new[self.main], "M8[ns]")
            )
            key = key.astype("i8") if is_date(key) else key
            order = np.argsort(key, kind="stable") if self.sorted == "all" else self._order_within(key)
        return with_columns(self.data if table is None else table, new, order)

    def _order_within(self, key):
        order, start = np.arange(self.n), 0
        for end in list(np.flatnonzero(np.diff(self.strata)) + 1) + [self.n]:
            order[start:end] = start + np.argsort(key[start:end], kind="stable")
            start = end
        return order

    def _swap(self, rng):
        k = len(self.levels)
        carrier = np.full(k, -1)
        carrier[self.lab[::-1]] = np.arange(self.n)[::-1]
        if k == 2:
            return carrier[self.lab ^ rng.integers(0, 2, self.n_blocks)[self.block]]
        new = self.lab.copy()
        for i in range(self.n_blocks):
            rows = self.rows[i]
            here = np.unique(self.lab[rows])
            if len(here) > 1:
                new[rows] = rng.permutation(here)[np.searchsorted(here, self.lab[rows])]
        return carrier[new]

    @staticmethod
    def _shift(a, by):
        if not is_date(a):
            return a + by
        month, months = a.astype("M8[M]"), np.asarray(12 * by, "m8[M]")
        new = (month + months).astype(a.dtype) + (a - month.astype(a.dtype))
        spilled = new.astype("M8[M]") != month + months  # 29 February in an ordinary year
        return np.where(spilled, new - np.timedelta64(1, "D"), new).astype(a.dtype)

    @property
    def unit(self):
        """What one block is called: "clinic", "year", or just "block"."""
        w = self.words
        if w.startswith("whole "):
            return w[6:-1]
        same = "blocks with the same "
        return w[len(same):] if w.startswith(same) and " and " not in w else "block"

    def describe(self):
        """What moves, in words."""
        b = f"{self.n_blocks:,}"
        what = self.words or "blocks"
        if self.kind == "labels":
            if self.n_blocks == self.n:
                s = f"single rows ({b})"
            else:
                s = f"{what} ({b})"
            if len(self.levels) <= 6 and not (self.numeric and len(self.levels) > 6):
                c = np.bincount(self.usual, minlength=len(self.levels))
                s = s[:-1] + ": " + ", ".join(f"{k} {short(v)}" for k, v in zip(c, self.levels)) + ")"
            if self.agreement < 1:
                s += f"; {round((1 - self.agreement) * self.n)} rows differ from the rest of their block and follow it"
            return s
        if self.kind == "calendar":
            return f"whole years ({b}) change places"
        if self.kind == "swap":
            return f"{what} ({b}); group names are exchanged inside each one"
        return f"{what} ({b}) are put in another order"


def short(v):
    if isinstance(v, np.datetime64):
        return str(v.astype("M8[D]"))
    return repr(str(v)) if isinstance(v, (str, np.str_)) else str(v)
