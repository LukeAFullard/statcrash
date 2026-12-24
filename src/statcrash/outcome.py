"""The measured column: reading it as people write it, planting known changes, and varying how much blocks differ.

Inside, an outcome is always an array of numbers. The analysis never sees those: it gets "yes" and "no", "<0.01" and
"0.35", or named categories back, exactly as they were in its table.
"""

from __future__ import annotations

import re

import numpy as np

from . import table as T

NUMBER = re.compile(r"\s*(<=|>=|<|>|≤|≥)?\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")
YES = {"yes", "y", "true", "t", "positive", "pos", "present", "success", "pass", "passed", "event", "case", "died", "dead"}
MOST = 20


class Outcome:
    """One measured column. ``form`` says how it is written:

    * ``number``: numbers, or True and False;
    * ``text``: numbers written as text, perhaps with limits such as "<0.01" or ">2400";
    * ``pair``: two words, such as yes and no, read as 1 and 0;
    * ``groups``: three or more categories, read as 0, 1, 2, ...
    """

    def __init__(self, data, key):
        self.key, self.levels, self.limits, self.ordered = key, None, {}, False
        self._known = {}
        a = T.column(data, key)
        if a.dtype.kind in "biuf":
            self.form = "number"
            return
        if T.is_date(a):
            raise ValueError(f"the outcome {key!r} holds dates; turn it into a number first, such as days since the start")
        there = [v for v in a[~T.missing(a)].tolist()]
        match = {v: NUMBER.match(str(v)) for v in set(there)}
        if there and all(match.values()):
            self.form = "text"
            for v, m in match.items():
                x = float(m[2])
                if m[1]:  # "<0.01" lies just below 0.01, and ">2400" just above 2400
                    x += (1 if m[1][0] in ">≥" else -1) * 1e-9 * (abs(x) or 1.0)
                    self.limits.setdefault(x, v)
                self._known[v] = x
            self._as_text = all(isinstance(v, str) for v, m in match.items() if not m[1])
            return
        dtype = getattr(data[key], "dtype", None)
        self.ordered = bool(getattr(dtype, "ordered", False))
        used = set(there)
        if len(used) < 2:
            raise ValueError(f"every value of the outcome {key!r} is the same")
        self.levels = [v for v in dtype.categories if v in used] if self.ordered else T.codes(np.array(there, "O"))[1]
        named = hasattr(dtype, "categories")  # the user said that these are categories
        odd = [v for v, m in match.items() if not m]
        if not named and len(odd) < len(match) / 2:
            raise ValueError(
                f"the outcome {key!r} is mostly numbers, but {odd[0]!r} is not one. Leave such values empty (NaN) or drop those "
                "rows. If these are categories, say so with astype('category')"
            )
        if len(self.levels) > MOST or not named and len(self.levels) > max(5, len(there) / 3):
            raise ValueError(
                f"the outcome {key!r} holds text with {len(self.levels)} different values. It can be numbers, limits such as "
                f"'<0.01', yes and no, or up to {MOST} categories"
            )
        if len(self.levels) == 2 and str(self.levels[0]).strip().lower() in YES:
            self.levels = self.levels[::-1]
        self.form = "pair" if len(self.levels) == 2 else "groups"
        self._known = {v: float(i) for i, v in enumerate(self.levels)}

    @property
    def low(self):
        """The number standing for the lowest "<" limit, or None."""
        return min((x for x, v in self.limits.items() if str(v).strip()[0] in "<≤"), default=None)

    def describe(self):
        """How the column was read, where that is worth saying."""
        if self.form == "pair":
            return f", {str(self.levels[1])!r} against {str(self.levels[0])!r}"
        if self.form == "groups":
            return f", {len(self.levels)} categories"
        if self.limits:
            return f", with limits such as {str(next(iter(self.limits.values())))!r}"
        return ""

    def names(self):
        return self.levels if self.levels else ("no", "yes")

    def read(self, table):
        """The column as numbers, with NaN where a value is missing."""
        a = T.column(table, self.key)
        if self.form == "number":
            return a.astype(float)
        gap, known = T.missing(a), self._known
        return np.array(
            [np.nan if g else known[v] if v in known else float(v) for v, g in zip(a.tolist(), gap)], dtype=float
        )

    def write(self, table, new):
        """The column in its original form, holding the numbers ``new``. Values that did not change keep their text."""
        if self.form == "number":
            return T.like(table, self.key, new)
        a = T.column(table, self.key)
        out = np.empty(len(a), dtype=object)
        out[:] = a.tolist()
        now = self.read(table)
        for i in np.flatnonzero((new != now) & ~(np.isnan(new) & np.isnan(now))):
            x = float(new[i])
            if np.isnan(x):
                out[i] = np.nan
            elif self.levels:
                out[i] = self.levels[int(x)]
            else:
                out[i] = self.limits[x] if x in self.limits else f"{x:.6g}" if self._as_text else x
        s = table[self.key]
        return type(s)(out, index=s.index).astype(s.dtype) if hasattr(s, "array") else out

    def scores(self, y):
        """Columns of numbers in which rows can be compared: ranks, or one column of 0 and 1 for each category."""
        if self.form != "groups":
            return T.ranks(y)[:, None]
        share = np.bincount(y.astype(int), minlength=len(self.levels)) / len(y)
        return (y[:, None] == np.arange(len(self.levels))) / np.sqrt(np.maximum(share, 1e-12))


# --------------------------------------------------------------------------- planting a change
SIZES = {
    "multiply": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 9.0),
    "add": (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
    "flip": (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0),
}
SIZES["recode"] = SIZES["flip"]


class Plant:
    """Adds a known change to the outcome of a scrambled table.

    * ``multiply``: positive quantities that vary by factors (concentrations, counts) change by a percentage;
    * ``add``: other quantities change by a number of standard deviations;
    * ``flip``: yes/no outcomes gain that many percentage points of "yes", taken from the "no" rows;
    * ``recode``: rows of other categories move to the commonest one, or to the highest if categories have an order.

    Values piled up at the lowest level are taken for non-detects and stay there, because nobody can say
    whether a change would have lifted them over the limit. That makes the sensitivity slightly pessimistic.
    """

    def __init__(self, data, outcome, scramble, kind=None):
        self.form = Outcome(data, outcome)
        y = self.form.read(data)
        ok = y[np.isfinite(y)]
        if not len(ok) or ok.min() == ok.max():
            raise ValueError(f"every value of the outcome {outcome!r} is the same")
        self.outcome, self.main = outcome, scramble.main
        self.whole = bool(np.all(ok == np.round(ok)))
        spread = ok.std()
        only = {"pair": "flip", "groups": "recode"}.get(self.form.form)
        if kind is None or only:
            if kind not in (None, only):
                raise ValueError(f"effect={kind!r} does not suit {outcome!r}, which holds words; leave effect out")
            if only:
                kind = only
            elif set(np.unique(ok)) <= {0.0, 1.0}:
                kind = "flip"
            elif ok.min() >= 0 and spread > 0.3 * ok.mean():
                kind = "multiply"
            else:
                kind = "add"
        if kind not in SIZES:
            raise ValueError(f"effect must be one of {', '.join(SIZES)}")
        self.kind, self.sd = kind, float(spread)
        low = ok.min()
        self.floor = self.form.low
        if self.floor is None and kind == "multiply" and low > 0 and np.sum(ok == low) >= max(3, 0.05 * len(ok)):
            self.floor = low
        self.limits = np.array(sorted({*self.form.limits, *([] if self.floor is None else [self.floor])}))
        if kind == "recode":
            self.share = np.bincount(ok.astype(int), minlength=len(self.form.levels)) / len(ok)
            self.top = len(self.form.levels) - 1 if self.form.ordered else int(np.argmax(self.share))
        self.numeric, self.levels = scramble.numeric, scramble.levels
        self.span = None
        if self.numeric:
            a = T.column(data, self.main)
            a = a.astype("i8") if T.is_date(a) else a.astype(float)
            self.span = (float(a.min()), float(a.max()))
        # The group that appears last ("after" in a table in time order), or the highest number.
        self.target = (
            None
            if self.numeric
            else scramble.levels[-1]
            if scramble.levels_ranked
            else T.column(data, self.main)[
                max(np.flatnonzero(scramble.lab == i)[0] for i in range(len(scramble.levels)))
            ]
        )

    @property
    def most(self):
        return SIZES[self.kind][-1]

    def weight(self, table):
        a = T.column(table, self.main)
        if self.numeric:
            a = a.astype("i8") if T.is_date(a) else a.astype(float)
            return np.clip((a - self.span[0]) / (self.span[1] - self.span[0]), 0, 1)
        return (
            np.array([v == self.target for v in a.tolist()], dtype=float)
            if a.dtype.kind == "O"
            else (a == self.target).astype(float)
        )

    def __call__(self, table, size, rng):
        w, y = self.weight(table), self.form.read(table)
        if self.kind == "add":
            new = y + size * self.sd * w
        elif self.kind == "flip":
            hit = rng.random(len(y)) < abs(size) * w
            new = np.where(hit & np.isfinite(y), 1.0 if size > 0 else 0.0, y)
        elif self.kind == "recode":
            hit = (rng.random(len(y)) < abs(size) * w) & np.isfinite(y)
            if size > 0:
                new = np.where(hit, float(self.top), y)
            else:
                rest = np.where(np.arange(len(self.share)) == self.top, 0, self.share)
                new = np.where(hit & (y == self.top), rng.choice(len(rest), len(y), p=rest / rest.sum()), y)
        else:
            f = (1 + abs(size)) ** w
            new = y * f if size > 0 else y / f
        new = self._limited(y, new)
        if self.whole and self.kind == "multiply":  # counts stay counts
            new = np.floor(new + rng.random(len(new)))
        return T.with_columns(table, {self.outcome: self.form.write(table, new)})

    def _limited(self, y, new):
        """Results at a limit stay there, and nothing falls below the lowest one."""
        if not len(self.limits):
            return new
        return np.where(np.isin(y, self.limits), y, new if self.floor is None else np.fmax(new, self.floor))

    def without_effect(self, data, scramble, rng):
        """The table with its own effect of ``no_effect`` taken out of the outcome.

        Scrambling whole blocks would otherwise turn a real effect into extra differences between blocks, and sound
        analyses would be accused of false alarms. The effect removed is the one that leaves no rank correlation.
        """
        y = self.form.read(data)
        good = np.isfinite(y)
        base = scramble.base
        if self.numeric:
            parts = [(self.weight(data), good)]
        else:
            parts = [
                ((scramble.lab == i).astype(float), good & np.isin(scramble.lab, (0, i)))
                for i in range(1, len(scramble.levels))
            ]
        X = np.stack([np.ones(len(y))] + [w for w, _ in parts], axis=1)
        if self.kind == "recode":
            K = len(self.share)
            one = (y[:, None] == np.arange(K)).astype(float)
            now = np.clip(X @ np.linalg.lstsq(X[good], one[good], rcond=None)[0], 1e-6, 1)
            now /= now.sum(axis=1, keepdims=True)
            short_of = np.maximum(self.share - now, 0) + 1e-12                 # where rows are missing in this group
            to = np.argmax(np.cumsum(short_of, axis=1) / short_of.sum(axis=1)[:, None] > rng.random((len(y), 1)), axis=1)
            c = np.where(good, y, 0).astype(int)
            leave = rng.random(len(y)) < 1 - self.share[c] / now[np.arange(len(y)), c]
            return T.with_columns(data, {self.outcome: self.form.write(data, np.where(leave & good, to, y))})
        if self.kind == "flip":
            now = np.clip(X @ np.linalg.lstsq(X[good], y[good], rcond=None)[0], 1e-6, 1 - 1e-6)
            aim, u = y[good].mean(), rng.random(len(y))
            y = np.where((y == 1) & (u < 1 - aim / now), 0.0, y)
            y = np.where((y == 0) & (u < 1 - (1 - aim) / (1 - now)), 1.0, y)
            return T.with_columns(data, {self.outcome: self.form.write(data, y)})

        def moved(g, w):
            return self._limited(y, y - g * w if self.kind == "add" else y * np.exp(-g * w))

        def left(g, w, rows):
            b = T.codes(base[rows])[0]
            v = T.ranks(moved(g, w)[rows])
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
            y = np.where(np.isin(y, self.limits), y, np.floor(y + rng.random(len(y))))
        return T.with_columns(data, {self.outcome: self.form.write(data, y)})

    def in_words(self, size):
        way = "a rise of" if size > 0 else "a fall of"
        if self.kind == "multiply":
            v = abs(size) if size > 0 else 1 - 1 / (1 + abs(size))
            amount = f"{100 * v:.0f}%"
        elif self.kind == "flip":
            no, yes = (repr(str(v)) if self.form.levels else v for v in self.form.names())
            return f"{100 * abs(size):.0f} in 100 {no if size > 0 else yes} rows turned to {yes if size > 0 else no}"
        elif self.kind == "recode":
            top = repr(str(self.form.levels[self.top]))
            return f"{100 * abs(size):.0f} in 100 " + (f"other rows turned to {top}" if size > 0 else f"{top} rows changed")
        else:
            amount = f"{abs(size) * self.sd:.3g} ({abs(size):.2g} SD)"
        return f"{way} {amount}"

    def where(self):
        if self.numeric:
            return f"from the lowest to the highest {self.main}"
        return f"in rows where {self.main} is {T.short(self.target)}"


# --------------------------------------------------------------------------- how much could blocks differ?
class Shake:
    """Tables like this one, with blocks that differ by a chosen amount.

    A table with few blocks says little about how much blocks differ, and by luck they can look more or less alike than
    they are. ``span`` holds the smallest and largest amount the table still allows (5% chance beyond each),
    ``middle`` the best guess, and
    ``table(amount, rng)`` gives every block a fresh random level of that size in place of its own.

    ``data`` has the effect of ``no_effect`` taken out. For words that is done by changing some answers, which also makes blocks
    more alike, so ``raw``, the table as it was, tells how much blocks differ. The effect is allowed for either way.
    """

    def __init__(self, data, plant, scramble, rng, B=400, raw=None):
        self.data, self.plant = data, plant
        was = plant.form.read(data if raw is None or plant.kind not in ("flip", "recode") else raw)
        y = plant.form.read(data)
        self.y, good = y, np.isfinite(y)
        self.cell = T.codes(
            scramble.block * len(scramble.levels) + scramble.lab if scramble.kind == "swap" else scramble.block
        )[0]
        self.level = y
        if plant.kind == "multiply":
            self.level = np.log(np.maximum(y, 0.5 * y[good & (y > 0)].min()))
        c, base = self.cell[good], T.codes(scramble.base[good])[0]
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

        if plant.kind == "recode":
            v = np.zeros(len(v))  # (each category gets its own mean below)
            mean = np.zeros(len(n))

        def centred(a):  # cells in rows
            return a - (np.stack([np.bincount(base_of, n * k) for k in a.T], axis=1) / size[:, None])[base_of]

        X = centred(np.stack([np.bincount(c, k) / n for k in w], axis=1)) * np.sqrt(n)[:, None]
        Q = np.linalg.qr(X)[0][:, : np.linalg.matrix_rank(X)] if np.any(np.abs(X) > 1e-9) else X[:, :0]

        def spread(m):
            r = centred(m) * np.sqrt(n)[:, None]
            return np.sum(r * r, axis=0) - np.sum((Q.T @ r) ** 2, axis=0)

        if plant.kind == "recode":
            self._categories(was[good].astype(int), y[good].astype(int), c, use, base_of, n, spread, rng, B)
            return
        seen = spread(mean[:, None] if plant.kind != "flip" else (np.bincount(c, was[good]) / n)[:, None])[0]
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

    def _categories(self, was, now, c, use, base_of, n, spread, rng, B):
        """The same for three or more categories: each block has its own shares, scattered around the common ones.

        An amount of 0 means the same shares in every block, and near 1 a different single category in each.
        """
        K = len(self.plant.share)
        count, flat = np.zeros((len(n), K)), np.zeros((len(n), K))
        np.add.at(count, (c, was), 1)
        np.add.at(flat, (c, now), 1)
        total = np.zeros((base_of.max() + 1, K))
        np.add.at(total, base_of, flat)
        common = (total / total.sum(axis=1, keepdims=True))[base_of]
        weigh = 1 / np.maximum(self.plant.share, 1e-12)
        B = int(np.clip(4e6 / (len(n) * K), 100, B))

        def surplus(share):  # cells, tries, categories
            return sum(weigh[j] * spread(share[:, :, j]) for j in range(K))

        seen = surplus((count / n[:, None])[:, None, :])[0]

        def share_above(t):
            p = np.repeat(common[:, None, :], B, axis=1) if t <= 0 else self._scatter(common[:, None, :], t, rng, B)
            return np.mean(surplus(rng.multinomial(n[:, None], p) / n[:, None, None]) >= seen)

        def solve(share):
            if share_above(0.0) >= share:
                return 0.0
            lo, hi = 0.0, 0.99
            for _ in range(10):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if share_above(mid) < share else (lo, mid)
            return (lo + hi) / 2

        self.span, self.middle = (solve(0.05), solve(0.95)), solve(0.5)
        self.common = np.full((int(self.cell.max()) + 1, K), 1.0 / K)
        self.common[use] = common

    @staticmethod
    def _scatter(p, t, rng, B=None):
        size = p.shape if B is None else (p.shape[0], B, p.shape[2])
        g = rng.gamma(np.broadcast_to(p * (1 / t**2 - 1), size)) + 1e-300 * p
        g = np.where(g.sum(axis=-1, keepdims=True) > 0, g, p)
        g = g / g.sum(axis=-1, keepdims=True)
        return g / g.sum(axis=-1, keepdims=True)

    def table(self, amount, rng):
        if self.plant.kind == "recode":
            p = (self.common if amount <= 0 else self._scatter(self.common, amount, rng))[self.cell]
            new = np.minimum(np.sum(np.cumsum(p, axis=1) < rng.random((len(p), 1)), axis=1), p.shape[1] - 1)
            new = np.where(np.isfinite(self.y), new, np.nan)
            return T.with_columns(self.data, {self.plant.outcome: self.plant.form.write(self.data, new)})
        shift = (self.off + np.hypot(amount, self.noise) * rng.normal(size=len(self.off)))[self.cell]
        limits = self.plant.form.limits
        if self.plant.kind == "flip":
            p = np.bincount(self.cell, np.nan_to_num(self.y)) / np.maximum(np.bincount(self.cell, np.isfinite(self.y)), 1)
            new = np.where(
                np.isfinite(self.y), rng.random(len(self.y)) < np.clip(p[self.cell] + shift, 0, 1), np.nan
            )
        elif self.plant.kind == "add":
            new = self.y + shift
            if limits:
                new = self._past_limits(new, lambda x, up: x + (1 if up else -1) * self.sd * abs(rng.normal(size=len(new))) + shift)
        else:
            new = self.y * np.exp(shift)
            if limits:
                new = self._past_limits(new, lambda x, up: x * (1 - rng.random(len(new))) ** (-1 if up else 1) * np.exp(shift))
            elif self.plant.floor is not None:
                new = np.maximum(new, self.plant.floor)
            if self.plant.whole:
                new = np.floor(new + rng.random(len(new)))
        return T.with_columns(self.data, {self.plant.outcome: self.plant.form.write(self.data, new.astype(float))})

    def _past_limits(self, new, true):
        """A result such as "<0.01" is somewhere below 0.01, so when its block goes up it may rise above the limit.

        ``true(limit, up)`` draws where such results may really lie, after the block has moved.
        """
        for x, v in self.plant.form.limits.items():
            up = str(v).strip()[0] in ">≥"
            real = true(x, up)
            new = np.where(self.y != x, new, np.minimum(real, x) if up else np.maximum(real, x))
        return new if self.plant.floor is None else np.fmax(new, self.plant.floor)
