"""Working on somebody's real table: what moves together, a fair way to scramble it, and planting a change.

A table is a pandas DataFrame or a dict of equally long arrays. pandas is never imported here: whatever is needed
from it is reached through the table itself.
"""

from __future__ import annotations

import math

import numpy as np

PARTS = {"year": "Y", "month": "M", "day": "D"}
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
    return np.asarray(s)


def like(data, key, value):
    """``value`` in the form the column has in the table: its time zone, whole numbers or True and False."""
    s = data[key]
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
    """A private copy with some columns replaced, and then the rows put in ``order``."""
    if hasattr(data, "columns"):
        out = data.copy()
        for k, v in new.items():
            out[k] = v
        if order is not None:
            out = out.iloc[order]
            out.index = data.index
        return out
    out = {k: np.array(new.get(k, v)) for k, v in data.items()}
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
        a = column(data, k)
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
            return parts[key], f"whole {key}s"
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
        self.data, self.cols, self.words = data, list(no_effect), words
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
            new = {k: like(self.data, k, self._shift(column(self.data, k), to - self.year)) for k in cols}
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
        month = a.astype("M8[M]")
        new = (month + 12 * by).astype(a.dtype) + (a - month.astype(a.dtype))
        spilled = new.astype("M8[M]") != month + 12 * by  # 29 February in an ordinary year
        return np.where(spilled, new - np.timedelta64(1, "D"), new).astype(a.dtype)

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


# --------------------------------------------------------------------------- planting a change
SIZES = {
    "multiply": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 9.0),
    "add": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
    "flip": (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0),
}


class Plant:
    """Adds a known change to the outcome of a scrambled table.

    * ``multiply``: positive quantities that vary by factors (concentrations, counts) change by a percentage;
    * ``add``: other quantities change by a number of standard deviations;
    * ``flip``: yes/no outcomes gain that many percentage points of "yes", taken from the "no" rows.

    Values piled up at the lowest level are taken for non-detects and stay there, because nobody can say
    whether a change would have lifted them over the limit. That makes the sensitivity slightly pessimistic.
    """

    def __init__(self, data, outcome, scramble, kind=None):
        try:
            y = column(data, outcome).astype(float)
        except (TypeError, ValueError):
            raise ValueError(f"the outcome {outcome!r} must hold numbers (use 0 and 1 for no and yes)") from None
        ok = y[np.isfinite(y)]
        self.outcome, self.main = outcome, scramble.main
        self.whole = bool(np.all(ok == np.round(ok)))
        spread = ok.std()
        if kind is None:
            if set(np.unique(ok)) <= {0.0, 1.0}:
                kind = "flip"
            elif ok.min() >= 0 and spread > 0.3 * ok.mean():
                kind = "multiply"
            else:
                kind = "add"
        if kind not in SIZES:
            raise ValueError(f"effect must be one of {', '.join(SIZES)}")
        self.kind, self.sd = kind, float(spread)
        low = ok.min()
        self.floor = (
            low if kind == "multiply" and low > 0 and np.sum(ok == low) >= max(3, 0.05 * len(ok)) else None
        )
        self.numeric, self.levels = scramble.numeric, scramble.levels
        self.span = None
        if self.numeric:
            a = column(data, self.main)
            a = a.astype("i8") if is_date(a) else a.astype(float)
            self.span = (float(a.min()), float(a.max()))
        # The group that appears last ("after" in a table in time order), or the highest number.
        self.target = (
            None
            if self.numeric
            else scramble.levels[-1]
            if scramble.levels_ranked
            else column(data, self.main)[
                max(np.flatnonzero(scramble.lab == i)[0] for i in range(len(scramble.levels)))
            ]
        )

    @property
    def most(self):
        return SIZES[self.kind][-1]

    def weight(self, table):
        a = column(table, self.main)
        if self.numeric:
            a = a.astype("i8") if is_date(a) else a.astype(float)
            return np.clip((a - self.span[0]) / (self.span[1] - self.span[0]), 0, 1)
        return (
            np.array([v == self.target for v in a.tolist()], dtype=float)
            if a.dtype.kind == "O"
            else (a == self.target).astype(float)
        )

    def __call__(self, table, size, rng):
        w, y = self.weight(table), column(table, self.outcome).astype(float)
        if self.kind == "add":
            new = y + size * self.sd * w
        elif self.kind == "flip":
            hit = rng.random(len(y)) < abs(size) * w
            new = np.where(hit, 1.0 if size > 0 else 0.0, y)
        else:
            f = (1 + abs(size)) ** w
            new = y * f if size > 0 else y / f
            if self.floor is not None:
                new = np.where(y == self.floor, y, np.maximum(new, self.floor))
        if self.whole and self.kind == "multiply":  # counts stay counts
            new = np.floor(new + rng.random(len(new)))
        return with_columns(table, {self.outcome: like(table, self.outcome, new)})

    def without_effect(self, data, scramble, rng):
        """The table with its own effect of ``no_effect`` taken out of the outcome.

        Scrambling whole blocks would otherwise turn a real effect into extra differences between blocks, and sound
        analyses would be accused of false alarms. The effect removed is the one that leaves no rank correlation.
        """
        y = column(data, self.outcome).astype(float)
        good = np.isfinite(y)
        base = scramble.base
        if self.numeric:
            parts = [(self.weight(data), good)]
        else:
            parts = [
                ((scramble.lab == i).astype(float), good & np.isin(scramble.lab, (0, i)))
                for i in range(1, len(scramble.levels))
            ]
        if self.kind == "flip":
            X = np.stack([np.ones(len(y))] + [w for w, _ in parts], axis=1)
            now = np.clip(X @ np.linalg.lstsq(X[good], y[good], rcond=None)[0], 1e-6, 1 - 1e-6)
            aim, u = y[good].mean(), rng.random(len(y))
            y = np.where((y == 1) & (u < 1 - aim / now), 0.0, y)
            y = np.where((y == 0) & (u < 1 - (1 - aim) / (1 - now)), 1.0, y)
            return with_columns(data, {self.outcome: like(data, self.outcome, y)})

        def moved(g, w):
            if self.kind == "add":
                return y - g * w
            new = y * np.exp(-g * w)
            return new if self.floor is None else np.where(y == self.floor, y, np.maximum(new, self.floor))

        def left(g, w, rows):
            b = codes(base[rows])[0]
            v = ranks(moved(g, w)[rows])
            return float(np.sum((v - (np.bincount(b, v) / np.bincount(b))[b]) * w[rows]))

        for w, rows in parts:
            ok = y[rows]
            reach = np.ptp(ok) if self.kind == "add" else np.ptp(np.log(ok[ok > 0]))
            lo, hi = -2 * reach, 2 * reach
            if not (left(lo, w, rows) > 0 > left(hi, w, rows)):
                continue
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if left(mid, w, rows) > 0 else (lo, mid)
            y = moved((lo + hi) / 2, w)
        if self.whole and self.kind == "multiply":
            y = np.floor(y + rng.random(len(y)))
        return with_columns(data, {self.outcome: like(data, self.outcome, y)})

    def in_words(self, size):
        way = "rise" if size > 0 else "fall"
        if self.kind == "multiply":
            v = abs(size) if size > 0 else 1 - 1 / (1 + abs(size))
            amount = f"{100 * v:.0f}%"
        elif self.kind == "flip":
            return f"{100 * abs(size):.0f} in 100 {'no' if size > 0 else 'yes'} rows turned to {'yes' if size > 0 else 'no'}"
        else:
            amount = f"{abs(size) * self.sd:.3g} ({abs(size):.2g} SD)"
        return f"{amount} {way}"

    def where(self):
        if self.numeric:
            return f"from the lowest to the highest {self.main}"
        return f"in rows where {self.main} is {short(self.target)}"


# --------------------------------------------------------------------------- how much could blocks differ?
class Shake:
    """Tables like this one, with blocks that differ by a chosen amount.

    A table with few blocks says little about how much blocks differ, and by luck they can look more or less alike than
    they are. ``span`` holds the smallest and largest amount the table still allows (5% chance beyond each),
    ``middle`` the best guess, and
    ``table(amount, rng)`` gives every block a fresh random level of that size in place of its own.
    """

    def __init__(self, data, plant, scramble, rng, B=400):
        self.data, self.plant = data, plant
        y = column(data, plant.outcome).astype(float)
        self.y, good = y, np.isfinite(y)
        self.cell = codes(
            scramble.block * len(scramble.levels) + scramble.lab if scramble.kind == "swap" else scramble.block
        )[0]
        self.level = y
        if plant.kind == "multiply":
            self.level = np.log(np.maximum(y, 0.5 * y[good & (y > 0)].min()))
        c, base = self.cell[good], codes(scramble.base[good])[0]
        use, c = np.unique(c, return_inverse=True)
        v, n = self.level[good], np.bincount(c)
        mean = np.bincount(c, v) / n
        base_of = np.zeros(len(n), int)
        base_of[c] = base
        size = np.bincount(base_of, n)
        self.sd = float(np.sqrt(max(np.sum((v - mean[c]) ** 2) / max(len(v) - len(n), 1), 1e-300)))
        w = (
            [plant.weight(data)[good]]
            if plant.numeric
            else [(scramble.lab[good] == i).astype(float) for i in range(1, len(scramble.levels))]
        )

        def centred(a):  # cells in rows
            return a - (np.stack([np.bincount(base_of, n * k) for k in a.T], axis=1) / size[:, None])[base_of]

        X = centred(np.stack([np.bincount(c, k) / n for k in w], axis=1)) * np.sqrt(n)[:, None]
        Q = np.linalg.qr(X)[0][:, : np.linalg.matrix_rank(X)] if np.any(np.abs(X) > 1e-9) else X[:, :0]

        def spread(m):
            r = centred(m) * np.sqrt(n)[:, None]
            return np.sum(r * r, axis=0) - np.sum((Q.T @ r) ** 2, axis=0)

        seen = spread(mean[:, None])[0]
        z = rng.normal(size=(len(n), B))
        e = rng.normal(size=(len(n), B)) * self.sd / np.sqrt(n)[:, None]

        def share_above(t):
            return np.mean(spread(t * z + e) >= seen)

        def solve(share):
            if share_above(0.0) >= share:
                return 0.0
            lo, hi = 0.0, self.sd
            while share_above(hi) < share and hi < 1e3 * self.sd:
                lo, hi = hi, 2 * hi
            for _ in range(12):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if share_above(mid) < share else (lo, mid)
            return (lo + hi) / 2

        self.span, self.middle = (solve(0.05), solve(0.95)), solve(0.5)
        whole = np.bincount(base_of, n * mean) / size  # each block starts from its base's mean ...
        self.off = np.zeros(int(self.cell.max()) + 1)
        self.off[use] = whole[base_of] - mean  # ... and gets a level of its own from there
        self.noise = np.zeros(len(self.off))
        if plant.kind != "flip":  # (yes/no rows are drawn afresh, which brings its own noise)
            self.noise[use] = self.sd / np.sqrt(n)

    def table(self, amount, rng):
        shift = (self.off + np.hypot(amount, self.noise) * rng.normal(size=len(self.off)))[self.cell]
        if self.plant.kind == "flip":
            p = np.bincount(self.cell, np.nan_to_num(self.y)) / np.bincount(self.cell)
            new = np.where(
                np.isfinite(self.y), rng.random(len(self.y)) < np.clip(p[self.cell] + shift, 0, 1), np.nan
            )
        elif self.plant.kind == "add":
            new = self.y + shift
        else:
            new = self.y * np.exp(shift)
            if self.plant.floor is not None:
                new = np.maximum(new, self.plant.floor)
            if self.plant.whole:
                new = np.floor(new + rng.random(len(new)))
        return with_columns(
            self.data, {self.plant.outcome: like(self.data, self.plant.outcome, new.astype(float))}
        )
