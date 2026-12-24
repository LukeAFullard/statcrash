"""The measured column: reading it as people write it, planting known changes, and varying how much blocks differ.

Inside, an outcome is always an array of numbers. The analysis never sees those: it gets "yes" and "no", "<0.01" and
"0.35", or named categories back, exactly as they were in its table.
"""

from __future__ import annotations

import math
import re
from statistics import NormalDist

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


# --------------------------------------------------------------------------- blocks and what sets them apart
class Cells:
    """The rows that keep one level when blocks move: whole blocks, or the groups inside each block when those trade places.

    ``apart`` splits differences between cells into the part that follows ``no_effect`` and the rest.
    """

    def __init__(self, data, plant, scramble, good):
        s = scramble
        self.cell = T.codes(s.block * len(s.levels) + s.lab if s.kind == "swap" else s.block)[0]
        self.use, self.c = np.unique(self.cell[good], return_inverse=True)
        base = T.codes(s.base[good])[0]
        self.n = np.bincount(self.c)
        self.base_of = np.zeros(len(self.n), int)
        self.base_of[self.c] = base
        self.size = np.bincount(self.base_of, self.n)
        w = [plant.weight(data)[good]] if plant.numeric else [s.lab[good] == i for i in range(1, len(s.levels))]
        X = self.centred(self.means(np.stack(w, axis=1).astype(float))) * np.sqrt(self.n)[:, None]
        self.Q = np.linalg.qr(X)[0][:, : np.linalg.matrix_rank(X)] if np.any(np.abs(X) > 1e-9) else X[:, :0]
        #: Independent differences between cells: all of them, and those left once the effect is taken out.
        self.free = len(self.n) - len(self.size)
        self.left = self.free - self.Q.shape[1]

    def means(self, rows):
        """Mean of every cell, for rows with one or more columns."""
        return np.stack([np.bincount(self.c, k) for k in rows.reshape(len(self.c), -1).T], axis=1) / self.n[:, None]

    def common(self, m):
        """The mean of the base that each cell belongs to."""
        return (np.stack([np.bincount(self.base_of, self.n * k) for k in m.T], axis=1) / self.size[:, None])[self.base_of]

    def centred(self, m):
        return m - self.common(m)

    def spread(self, m):
        """How much cells differ, apart from the effect: a weighted sum of squares for every column."""
        r = self.centred(m) * np.sqrt(self.n)[:, None]
        return np.sum(r * r, axis=0) - np.sum((self.Q.T @ r) ** 2, axis=0)

    def rest(self, m):
        """The differences between cells that do not follow the effect."""
        root = np.sqrt(self.n)[:, None]
        r = self.centred(m)
        return r - self.Q @ (self.Q.T @ (r * root)) / root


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

    def __init__(self, data, outcome, scramble, kind=None, form=None):
        self.form = Outcome(data, outcome) if form is None else form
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

    def levels_of(self, y, good, rng):
        """The scale on which blocks shift: logarithms where changes act by a factor. Results at a limit get a likely value.

        "<0.01" is somewhere below 0.01. Where, is drawn from the bell curve that fits the results that can be seen. Left
        at the limit they would all be equal, and blocks would look more alike than they are.
        """
        level = np.log(np.maximum(y, 0.5 * y[good & (y > 0)].min())) if self.kind == "multiply" else y.copy()
        hidden = good & np.isin(y, self.limits)
        if not hidden.any():
            return level
        bell, v = NormalDist(), level[good]
        z = np.array([bell.inv_cdf(p) for p in (T.ranks(v) - 0.5) / len(v)])
        shown = ~hidden[good]
        mid, sd = v.mean(), v.std()
        if shown.sum() >= 5 and np.ptp(z[shown]) > 0 and np.ptp(v[shown]) > 0:
            sd, mid = np.polyfit(z[shown], v[shown], 1)
        sd = max(float(sd), 1e-12)
        for x in self.limits:
            here = np.flatnonzero(hidden & (y == x))
            up = str(self.form.limits.get(x, "<")).strip()[0] in ">≥"
            edge = float(np.clip(bell.cdf((level[here[0]] - mid) / sd), 1e-9, 1 - 1e-9)) if len(here) else 0.5
            u = edge + (1 - edge) * rng.random(len(here)) if up else edge * rng.random(len(here))
            level[here] = [mid + sd * bell.inv_cdf(p) for p in np.clip(u, 1e-12, 1 - 1e-12)]
        return level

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

    def nothing_to_find(self, data, scramble, rng, flat=None):
        """The table without its own effect, and with blocks that differ as much as they would have done without it.

        Taking an effect out also takes away a share of the differences between blocks, because by luck blocks in
        one group are a little higher than in the other. With ten blocks in two groups that is one part in nine.
        """
        flat = self.without_effect(data, scramble, rng) if flat is None else flat
        words = self.kind in ("flip", "recode")
        y = self.form.read(data if words else flat)
        good = np.isfinite(y)
        cells = Cells(data, self, scramble, good)
        if scramble.n_blocks == scramble.n or cells.left < 1:
            return flat
        more = math.sqrt(cells.free / cells.left)
        if words:
            y[good] = self._shifted(y[good].astype(int), cells, more, rng)
            return T.with_columns(data, {self.outcome: self.form.write(data, y)})
        level = y if self.kind == "add" else np.log(np.maximum(y, 0.5 * y[good & (y > 0)].min()))
        off = np.zeros(int(cells.cell.max()) + 1)
        off[cells.use] = (more - 1) * cells.centred(cells.means(level[good]))[:, 0]
        new = self._limited(y, y + off[cells.cell] if self.kind == "add" else y * np.exp(off[cells.cell]))
        if self.whole and self.kind == "multiply":
            new = np.where(np.isin(new, self.limits), new, np.floor(new + rng.random(len(new))))
        return T.with_columns(flat, {self.outcome: self.form.write(flat, new)})

    def _shifted(self, k, cells, more, rng):
        """Answers changed so that every block keeps its own share of each category, moved by the same amount in a group."""
        K = 2 if self.kind == "flip" else len(self.share)
        share = cells.means((k[:, None] == np.arange(K)).astype(float))
        common = cells.common(share)
        for i in range(30):  # shares cannot leave 0 to 1, and holding them there brings some of the effect back
            new = np.clip(common + cells.rest(share) * (more if i == 0 else 1.0), 0, 1)
            new /= new.sum(axis=1, keepdims=True)
            done, share = np.max(np.abs(new - share)) < 1e-4, new
            if done:
                break
        want = cells.n[:, None] * share
        count = np.floor(want + 1e-9)
        spare = want - count
        rows = np.split(np.argsort(cells.c, kind="stable"), np.cumsum(cells.n)[:-1])
        k = k.copy()
        for i, r in enumerate(rows):
            short_by = int(round(cells.n[i] - count[i].sum()))
            if short_by:  # the last few rows go to categories in proportion to what was rounded off
                key = np.log(np.maximum(spare[i], 1e-300)) + rng.gumbel(size=K)
                count[i, np.argsort(-key)[:short_by]] += 1
            now = np.bincount(k[r], minlength=K)
            leave = [rng.permutation(r[k[r] == j])[: int(now[j] - count[i, j])] for j in range(K) if now[j] > count[i, j]]
            if leave:
                to = np.repeat(np.arange(K), np.maximum(count[i] - now, 0).astype(int))
                k[rng.permutation(np.concatenate(leave))] = to
        return k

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
        self.data, self.plant, self.rng, self.B = data, plant, rng, B
        was = plant.form.read(data if raw is None or plant.kind not in ("flip", "recode") else raw)
        self.y = y = plant.form.read(data)
        good = np.isfinite(y)
        self.cells = cells = Cells(data, plant, scramble, good)
        self.cell = cells.cell
        if plant.kind == "recode":
            K = len(plant.share)
            words = (np.stack([was, y], axis=1)[good][:, :, None] == np.arange(K)).astype(float)
            common = cells.common(cells.means(words[:, 1]))
            self.share, self.weigh = common, 1 / np.maximum(plant.share, 1e-12)
            self.B = int(np.clip(4e6 / (len(cells.n) * K), 100, B))
            self.seen = float(self._surplus(cells.means(words[:, 0])[:, None, :])[0])
            self.common = np.full((int(self.cell.max()) + 1, K), 1.0 / K)
            self.common[cells.use] = common
            self.unit = 1.0
        else:
            v = plant.levels_of(y, good, rng)[good]
            if len(plant.limits):  # from here on "<0.01" is a number that lies below 0.01
                self.y = y.copy()
                self.y[good] = np.where(np.isin(y[good], plant.limits), np.exp(v) if plant.kind == "multiply" else v, y[good])
                self.at = y
            mean = cells.means(v)
            inside = np.sum((v - mean[cells.c, 0]) ** 2) / max(len(v) - len(cells.n), 1)
            self.unit = self.sd = float(np.sqrt(max(inside, 1e-300)))
            self.seen = float(cells.spread(cells.means(was[good]) if plant.kind == "flip" else mean)[0])
            self._z = rng.normal(size=(len(cells.n), B))
            self._e = rng.normal(size=(len(cells.n), B)) * self.sd / np.sqrt(cells.n)[:, None]
            self.off, self.noise = np.zeros((2, int(self.cell.max()) + 1))
            self.off[cells.use] = -cells.centred(mean)[:, 0]  # each block starts from its base's mean and gets a level of its own
            if plant.kind != "flip":  # (yes/no rows are drawn afresh, which brings its own noise)
                self.noise[cells.use] = self.sd / np.sqrt(cells.n)
        self.span = (self.unit * allowed([self], 0.05), self.unit * allowed([self], 0.95))
        self.middle = self.unit * allowed([self], 0.5)

    def _surplus(self, share):  # cells, tries, categories
        return sum(self.weigh[j] * self.cells.spread(share[:, :, j]) for j in range(share.shape[2]))

    def spreads(self, amount):
        """How much blocks differ in ``B`` tables made with ``amount``, on the scale of ``seen``."""
        if self.plant.kind != "recode":
            return self.cells.spread(amount * self._z + self._e)
        p, n = self.share[:, None, :], self.cells.n
        p = np.repeat(p, self.B, axis=1) if amount <= 0 else self._scatter(p, amount, self.rng, self.B)
        return self._surplus(self.rng.multinomial(n[:, None], p) / n[:, None, None])

    def rarity(self, amount, rng, B=4000):
        """Chance of blocks differing as much as they do here if ``amount`` were right."""
        few, count = self.B, 0
        for _ in range(-(-B // few)):
            if self.plant.kind != "recode":
                self._z = rng.normal(size=self._z.shape)
                self._e = rng.normal(size=self._e.shape) * self.sd / np.sqrt(self.cells.n)[:, None]
            count += np.sum(self.spreads(amount) >= self.seen)
        return (count + 1) / (-(-B // few) * few + 1)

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
        if self.plant.kind == "flip":
            p = np.bincount(self.cell, np.nan_to_num(self.y)) / np.maximum(np.bincount(self.cell, np.isfinite(self.y)), 1)
            new = np.where(
                np.isfinite(self.y), rng.random(len(self.y)) < np.clip(p[self.cell] + shift, 0, 1), np.nan
            )
        elif self.plant.kind == "add":
            new = self._seen_through_limits(self.y + shift)
        else:
            new = self._seen_through_limits(self.y * np.exp(shift))
            if self.plant.whole:
                new = np.where(np.isin(new, self.plant.limits), new, np.floor(new + rng.random(len(new))))
        return T.with_columns(self.data, {self.plant.outcome: self.plant.form.write(self.data, new.astype(float))})

    def _seen_through_limits(self, new):
        """What would be reported: "<0.01" for a result that is still below its limit, and a number for one that rose above it."""
        plant = self.plant
        for x in plant.limits:
            up = str(plant.form.limits.get(x, "<")).strip()[0] in ">≥"
            new = np.where(self.at != x, new, np.minimum(new, x) if up else np.maximum(new, x))
        return new if plant.floor is None else np.fmax(new, plant.floor)


def allowed(shakes, share):
    """How much blocks differ, as an amount that shows at least the difference seen in ``share`` of tables like these.

    The amount is in units of the difference between rows of one block. With several tables one amount is sought for all.
    Tables are put together on a log scale, so that one table with wildly different blocks does not decide for the rest.
    """
    w = [1 / (s.unit**2 * max(s.cells.left, 1)) for s in shakes]
    seen = sum(math.log(0.1 + k * s.seen) for k, s in zip(w, shakes)) - 1e-9
    B = min(s.B for s in shakes)

    def above(t):
        return np.mean(sum(np.log(0.1 + k * s.spreads(t * s.unit)[:B]) for k, s in zip(w, shakes)) >= seen)

    if above(0.0) >= share:
        return 0.0
    shares = any(s.plant.kind == "recode" for s in shakes)
    lo, hi = 0.0, 0.99 if shares else 1.0
    while not shares and above(hi) < share and hi < 1e3:
        lo, hi = hi, 2 * hi
    for _ in range(10 if shares else 12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if above(mid) < share else (lo, mid)
    return (lo + hi) / 2
