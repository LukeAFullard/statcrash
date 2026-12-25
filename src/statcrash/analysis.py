"""Does a whole analysis, run on your own table, find things that are not there?"""

from __future__ import annotations

import functools
import math
import multiprocessing as mp
import os
import re
import time
import warnings
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from . import outcome as O
from . import table as T
from .adapt import NoPValue, extract_p
from .engine import ALPHAS, CallTimeout, Tally, _time_limit, clopper_pearson, quiet

SURE = math.log(100)
#: Share of planted changes an analysis must find for a change of that size to count as detectable.
POWER = 0.8


class Judged:
    """A verdict from ``tally``, and from ``low`` and ``high``: the same if blocks differ as little or as much as the table allows."""

    @property
    def rate(self):
        return self.tally.rate(0)

    @property
    def interval(self):
        """Range for the rate on tables like this one."""
        lo, hi = clopper_pearson(self.tally.hits[0], self.tally.n, 0.99)
        if self.low is None:
            return lo, hi
        return min(self.rate, self.low.rate()), max(self.rate, self.high.rate())

    @property
    def status(self):
        """``sound``, ``false alarms``, ``unclear`` (this table cannot tell) or ``no answer``."""
        t = self.tally
        if t.failed > 0.5 * t.n:
            return "no answer"
        if t.fail_evidence() >= SURE and (self.low is None or self.low.fail_evidence() >= SURE):
            return "false alarms"
        if any(t.rate(i) > lim for i, lim in enumerate(t.limits)):
            return "unclear"
        if self.high is not None and clopper_pearson(self.high.hits[0], self.high.n, 0.9)[0] > t.limits[0]:
            return "unclear"
        return "sound"


@dataclass
class Checked(Judged):
    """How one analysis behaves on scrambled copies of the table."""

    name: str
    tally: Tally
    reported: float  # p-value on the real table
    fair: float  # share of scrambled copies that do at least as well
    cut: float  # p-value cut-off that gives 5% false alarms on this table
    detects: float | None = None  # smallest planted change found POWER of the time (signed), None if none
    curve: dict = field(default_factory=dict)  # planted size -> share found
    low: Tally | None = None  # the same if blocks differ as little as the table allows ...
    high: Tally | None = None  # ... and as much as it allows. None when single rows are scrambled


@dataclass
class Grouping:
    """Rows that resemble each other and always share a value of ``no_effect``, though nothing kept them together."""

    by: str
    words: str
    rates: dict  # analysis -> false-alarm rate when these blocks stay whole
    before: dict  # analysis -> the rate without that
    p: float  # chance of rows in a block being this alike by accident
    shares: bool = True  # does every block have a single value of no_effect?


@dataclass
class AnalysisReport:
    rows: int
    no_effect: list
    outcome: str
    inferred: bool
    scramble: T.Scramble
    plant: O.Plant
    results: list
    runs: int
    keep_together: object = None
    groupings: list = field(default_factory=list)
    looked_at: list = field(default_factory=list)
    nested: list = field(default_factory=list)  # columns whose rows share one value of no_effect, by design
    neighbours: tuple | None = None  # (what, correlation) when neighbouring blocks resemble each other
    pick_best: Tally | None = None
    seconds: float = 0.0

    def __getitem__(self, name):
        return next(r for r in self.results if r.name == name)

    @property
    def sound(self):
        """Names of the analyses that keep their promise, whichever way rows are grouped."""
        doubted = {name for g in self.groupings for name in g.rates}
        return [r.name for r in self.results if r.status == "sound" and r.name not in doubted]

    @property
    def ok(self):
        """Every analysis is sound, and no sign that the blocks were too small to show otherwise."""
        return len(self.sound) == len(self.results) and not self.groupings

    @property
    def best(self):
        """The sound analysis that finds the smallest change, or None."""
        able = [r for r in self.results if r.name in self.sound and r.detects is not None]
        return min(able, key=lambda r: abs(r.detects)).name if able else None

    def text(self):
        from .report import analysis_text

        return analysis_text(self)

    __str__ = __repr__ = text  # notebooks and R show the report too

    def to_dict(self):
        from .report import analysis_dict

        return analysis_dict(self)


# --------------------------------------------------------------------------- running
def _p(call, data, limit=120.0):
    """The analysis's p-value on a private copy of the table, or (nan, reason)."""
    try:
        with _time_limit(limit):
            p = float(call(T.with_columns(data, {})))
    except CallTimeout as e:
        return math.nan, str(e)
    except NoPValue as e:
        return math.nan, str(e)
    except Exception as e:
        return math.nan, f"{type(e).__name__}: {str(e)[:90]}"
    if not math.isfinite(p):
        return math.nan, "returned NaN"
    if p < -1e-9 or p > 1 + 1e-9:
        return math.nan, f"returned p = {p:.4g}, outside 0 to 1"
    return p, ""


#: What to run on: a table (or a Shake and an amount) to scramble, how to plant changes in it, and where its random numbers start.
Scene = namedtuple("Scene", "scramble table amount plant seed", defaults=(None, None, (0,)))

_JOB = None  # inherited by forked workers, so that analyses need no pickling


def _work(task):
    which, first, count, size, use = task
    calls, scenes, ask, shape = _JOB
    scramble, data, amount, plant, seed = scenes[which]
    out, why = np.full((count, len(use), *shape), np.nan), ""
    with quiet():
        for i in range(count):
            rng = np.random.default_rng([*seed, first + i])
            np.random.seed(int(rng.integers(2**32 - 1)))
            d = scramble.draw(rng, data if amount is None else data.table(amount, rng))
            if size:
                d = plant(d, size, rng)
            for j, k in enumerate(use):
                out[i, j], w = ask(calls[k], d)
                why = why or w
    return out, why


def _workers(wanted):
    """How many processes to use. Only forked ones can run analyses that were typed in, so elsewhere it is one."""
    if "fork" not in mp.get_all_start_methods() or mp.current_process().daemon:
        return 1
    return min(os.cpu_count() or 1, 8) if wanted is None else wanted


class _Lab:
    """Runs the analyses on many scrambled copies of a scene.

    The same copy number is the same scrambled table whatever is planted in it.
    """

    def __init__(self, calls, scenes, workers, cost, ask=_p, shape=()):
        self.job, self.pool = (calls, scenes, ask, shape), None
        self.chunk = int(np.clip(0.25 / max(cost, 1e-6), 1, 50))
        self.workers = _workers(workers)
        self.why = ""

    def __enter__(self):
        global _JOB
        _JOB = self.job
        if self.workers > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                self.pool = mp.get_context("fork").Pool(self.workers)
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.terminate()
            self.pool.join()

    def pvalues(self, runs, which, size=0.0, use=None):
        """Array of p-values, one row per scrambled copy and one column per analysis."""
        return self.each(runs, [which], size, use)[0]

    def each(self, runs, scenes, size=0.0, use=None, first=0):
        """The same for several scenes at once: a list of arrays. ``first`` leaves out copies that were done before."""
        global _JOB
        _JOB = self.job
        use = list(range(len(self.job[0]))) if use is None else use
        tasks = [
            (w, first + i, min(self.chunk, runs - i), size, use) for w in scenes for i in range(0, runs, self.chunk)
        ]
        bundle = max(1, len(tasks) // (40 * self.workers))
        got = self.pool.map(_work, tasks, chunksize=bundle) if self.pool else list(map(_work, tasks))
        self.why = self.why or next((w for _, w in got if w), "")
        k = len(tasks) // max(len(scenes), 1)
        return [np.concatenate([g for g, _ in got[i * k : (i + 1) * k]]) for i in range(len(scenes))]


def _tally(p, error=""):
    bad = np.isnan(p)
    return Tally(len(p), [int(np.sum(p <= a + 1e-12)) for a in ALPHAS], int(bad.sum()), error if bad.any() else "")


def _fair(p, reported):
    """Share of scrambled copies at least as striking as the real table. Failures count as striking, the safe side."""
    if math.isnan(reported):
        return math.nan
    return float((1 + np.sum(~(p > reported * (1 + 1e-9) + 1e-15))) / (len(p) + 1))


def _cut(p, alpha=ALPHAS[0]):
    q = np.sort(np.where(np.isnan(p), 0.0, p))
    k = int(math.floor(alpha * (len(q) + 1))) - 1
    return float(q[k]) if k >= 0 else 0.0


# --------------------------------------------------------------------------- reading the table
def _model_outcome(raw, data):
    """The column on the left of a fitted model's formula, if the analysis returns a fitted model."""
    for f in raw:
        with quiet():
            try:
                y = getattr(getattr(f(T.with_columns(data, {})), "model", None), "endog_names", None)
            except Exception:
                continue
        if isinstance(y, str):
            term = re.sub(r"\[[^\]]*\]", "", y)
            hit = [k for k in T.names(data) if re.search(rf"(?<![\w.]){re.escape(str(k))}(?!\w)", term)]
            if len(hit) == 1:
                return hit[0]
    return None


def _could_be_outcome(data, k, no_effect):
    a = T.column(data, k)
    if T.is_number(a) or a.dtype.kind == "b":
        return len(np.unique(a)) > 1
    if T.is_date(a):
        return False
    try:
        form = O.Outcome(data, k)
    except ValueError:
        return False
    if form.form == "text":
        return True
    c, tested = T.codes(a)[0], T.codes(T.column(data, no_effect))[0]
    tied = len(np.unique(c * (tested.max() + 1) + tested)) == c.max() + 1
    return not tied  # a class or a clinic with one treatment says who was measured, not what


def _find_outcome(calls, data, skip, rng, no_effect, ask=_p):
    """The one column whose shuffling changes an answer."""
    with quiet():
        base = [ask(c, data)[0] for c in calls]
        found = []
        for k in T.names(data):
            a = T.column(data, k)
            if k in skip or not _could_be_outcome(data, k, no_effect):
                continue
            for _ in range(3):
                other = T.with_columns(data, {k: T.taken(data, k, rng.permutation(len(a)))})
                if any(abs(ask(c, other)[0] - b) > 1e-9 for c, b in zip(calls, base) if b == b):
                    found.append(k)
                    break
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(
            f"which column is the outcome, the thing you measured? The analysis uses {', '.join(map(str, found))}. "
            f"Add, for example, outcome={found[0]!r}"
        )
    raise ValueError("could not work out which column is the outcome, the thing you measured. Name it with outcome=")


def _tries(n, most=999):
    """Permutations to use for a quick test on ``n`` values: fewer for very large tables."""
    return min(most, max(199, 2 * 10**7 // n))


def _alike(value, cell, base, rng, most=999):
    """Chance that the rows of a cell are this alike by accident, if single rows could trade places inside ``base``."""
    cell, base = T.codes(cell)[0], T.codes(base)[0]
    n, value = np.bincount(cell), value.reshape(len(cell), -1)
    value = np.stack([v - (np.bincount(base, v) / np.bincount(base))[base] for v in value.T], axis=1)

    def excess(v):
        return float(sum(np.sum(np.bincount(cell, k) ** 2 / n) for k in v.T))

    seen, B = excess(value) * (1 - 1e-12), _tries(len(value), most)
    return (1 + sum(excess(T.shuffled(value, base, rng)) >= seen for _ in range(B))) / (B + 1)


def _cells(s):
    return s.block * len(s.levels) + s.lab if s.kind == "swap" else s.block


def _candidates(data, scramble, no_effect, form, within, rng, most=999):
    """Columns and calendar units that could tie rows together: [(name, words, Scramble, chance of being this alike)].

    ``data`` has the effect of ``no_effect`` taken out already, so what is alike is not alike because of that.
    """
    outcome, y = form.key, form.read(data)
    good = np.isfinite(y)
    unit = T.codes(scramble.block[good])[0]
    size = np.bincount(unit)
    value = np.stack([np.bincount(unit, v) / size for v in form.scores(y[good]).T], axis=1)
    n = len(size)
    first = np.full(n, -1)
    rows = np.flatnonzero(good)
    first[unit[::-1]] = rows[::-1]
    options = {p: (c, f"whole {p}s") for p, c in T.date_parts(data).items()}
    for k in T.names(data):
        a = T.column(data, k)
        if k in no_effect or k in scramble.also or k == outcome or T.missing(a).any():
            continue
        options[k] = (T.codes(a)[0], f"blocks with the same {k}")
    main = T.years(T.column(data, no_effect[0]))
    if main is not None and "year" not in options:
        options["year"] = (T.codes(main)[0], "whole years")
    out, seen = [], []
    # Of columns that make the same blocks, the first gives its name. Names and whole numbers go before measurements.
    measured = {k for k in options if k in T.names(data) and _fractions(T.column(data, k))}
    for k, (c, words) in sorted(options.items(), key=lambda o: o[0] in measured):
        g = T.codes(c[first])[0]
        groups = len(np.unique(g))
        nested = np.array_equal(g[unit], T.codes(c[rows])[0]) or T.same_partition(
            unit, T.codes(unit * (c.max() + 1) + c[rows])[0]
        )
        if not 3 <= groups <= n / 1.5 or not nested or any(T.same_partition(g, s) for s in seen):
            continue
        try:
            s = T.Scramble(data, no_effect, c, words, within, outcome)
        except ValueError:
            continue
        seen.append(g)
        out.append((k, words, s, _alike(value, _cells(s)[first], s.base[first], rng, most)))
    # Visits of one patient have the same age, so they are alike "by age" too. Such a column counts only if it makes the finer
    # blocks alike as well. Years, months and days always count.
    calendar = {*T.date_parts(data), "year"}
    for i, (k, words, s, chance) in enumerate(out):
        for j, finer in enumerate(out):
            if i != j and k not in calendar and max(chance, finer[3]) <= 0.01 and _inside(seen[j], seen[i]):
                inner, at = T.codes(seen[j])[0], np.unique(T.codes(seen[j])[0], return_index=True)[1]
                means = np.stack([np.bincount(inner, v) / np.bincount(inner) for v in value.T], axis=1)
                chance = max(chance, _alike(means, seen[i][at], np.zeros(len(at), int), rng, most))
        out[i] = k, words, s, chance
    return out


def _fractions(a):
    """Is this a measured quantity, with values such as 1.7, and so not the name of anything?"""
    return a.dtype.kind == "f" and bool(np.any(a[np.isfinite(a)] % 1))


def _inside(fine, coarse):
    """Does every block of ``fine`` lie in one block of ``coarse``, with fewer blocks in ``coarse``?"""
    pairs = len(np.unique(np.stack([fine, coarse]), axis=1).T)
    return pairs == len(np.unique(fine)) > len(np.unique(coarse))


def _neighbours(data, scramble, form, rng, most=999):
    """Do blocks resemble the blocks next to them in time? (words, correlation, chance of that by accident), or None."""
    outcome, a = form.key, T.column(data, scramble.main)
    clock = a if T.is_date(a) else None
    if clock is None and T.years(a) is not None:
        clock = a
    if clock is None:
        d = [k for k in T.names(data) if T.is_date(T.column(data, k)) and not T.missing(T.column(data, k)).any()]
        y = [k for k in T.names(data) if k != outcome and T.years(T.column(data, k)) is not None]
        if len(d) != 1 and not y:
            return None
        clock = T.column(data, d[0] if len(d) == 1 else y[0])
    y = form.read(data)
    good = np.isfinite(y)
    t = clock.astype("i8").astype(float) if T.is_date(clock) else clock.astype(float)
    b = T.codes(scramble.block[good])[0]
    size = np.bincount(b)
    v = np.stack([np.bincount(b, k) / size for k in form.scores(y[good]).T], axis=1)
    t = np.bincount(b, t[good]) / size
    s = np.zeros(len(size), int)
    s[b] = scramble.strata[good]
    if len(v) < 8 or len(np.unique(t)) < len(t) / 2:
        return None
    order = np.lexsort((t, s))
    v, s, t = v[order], s[order], t[order]
    joined = s[1:] == s[:-1]
    if scramble.kind == "labels" and not scramble.numeric:  # a real difference must not look like memory
        lab = np.zeros(len(size), int)
        lab[b] = scramble.lab[good]
        X = np.eye(lab.max() + 1)[lab[order]]
    else:
        X = np.stack([np.ones(len(t)), (t - t.mean()) / (t.std() or 1)], axis=1)
    X = np.concatenate([X, np.eye(s.max() + 1)[s][:, 1:]], axis=1)
    U, size, _ = np.linalg.svd(X, full_matrices=False)
    U = U[:, size > 1e-9 * size[0]]
    v = v - U @ (U.T @ v)

    def lag(r):
        return float(np.sum((r[1:] * r[:-1])[joined]) / max(np.sum(r * r), 1e-300))

    seen, others = lag(v), []
    for _ in range(_tries(len(v), most)):
        r = v[rng.permutation(len(v))]
        others.append(lag(r - U @ (U.T @ r)))
    # In a short record even unrelated blocks look slightly opposed to each other, so compare with those.
    chance = (1 + sum(o >= seen for o in others)) / (len(others) + 1)
    return ("single rows" if scramble.n_blocks == scramble.n else scramble.words), seen - float(np.mean(others)), chance


# --------------------------------------------------------------------------- the check
def _smallest(found, sizes):
    """Smallest planted change that is found POWER of the time, by bisection over ``sizes``, and what was measured.

    ``found(size)`` gives the share of scrambled copies in which a change of that size was found.
    """
    curve = {}

    def power(i, sign):
        s = sign * sizes[i]
        if s not in curve:
            curve[s] = found(s)
        return curve[s]

    top = len(sizes) - 1
    sign = 1 if power(top, 1) >= POWER else -1
    if sign < 0 and power(top, -1) < POWER:
        return None, curve
    lo, hi = -1, top
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if power(mid, sign) >= POWER else (mid, hi)
    b, pb = sizes[hi], power(hi, sign)
    a, pa = (sizes[lo], power(lo, sign)) if lo >= 0 else (sizes[0], pb)
    return sign * (b if pb <= pa else a + (b - a) * (POWER - pa) / (pb - pa)), curve


def _worse(whole, before, status):
    """Do false alarms clearly become more frequent when other blocks are kept whole?"""
    more = max(whole.rate(i) / max(before.rate(i), lim) for i, lim in enumerate(whole.limits))
    return whole.fail_evidence() >= SURE and more > (1.0 if status == "sound" else 1.5)


def _missed(options, before, status):
    """Which options turn out to matter, and for which analyses: [(name, analyses)] in the order in which to ask about them.

    ``options`` holds {name: (is it inside another option?, tallies)}. Visits belong to a patient before they belong to a
    clinic, so finer blocks come first, and are named even when only the coarser ones make a big difference.
    """
    bad = {k: [j for j, t in enumerate(ts) if _worse(t, before[k][j], status[j])] for k, (_, ts) in options.items()}
    for k in [k for k, js in bad.items() if js]:
        for f, (inside, ts) in options.items():
            if f != k and inside(k) and not bad[f]:
                bad[f] = [j for j in bad[k] if ts[j].fail_evidence() >= SURE and ts[j].rate() > before[f][j].rate()]
    bad = {k: js for k, js in bad.items() if js}
    depth = {k: sum(f != k and options[f][0](k) for f in bad) for k in bad}
    return [(k, bad[k]) for k in sorted(bad, key=lambda k: (depth[k], -max(options[k][1][j].rate() for j in bad[k])))]


def _prepare(analysis, get, no_effect, find=extract_p):
    calls = (
        dict(analysis) if isinstance(analysis, dict) else {getattr(analysis, "__name__", "the analysis"): analysis}
    )
    calls = {"the analysis" if k == "<lambda>" else k: f for k, f in calls.items()}
    about = [no_effect] if isinstance(no_effect, str) else list(no_effect)
    pick = get or functools.partial(find, about=about)
    return list(calls), [functools.partial(lambda f, d: pick(f(d)), f) for f in calls.values()]


def _scrambler(data, no_effect, keep_together, within, outcome=None):
    cols = [no_effect] if isinstance(no_effect, str) else list(no_effect)
    for c in cols:
        if c not in T.names(data):
            raise ValueError(
                f"no column called {c!r}. The table has: {', '.join(map(str, T.names(data)))}"
                + (
                    ". It is the index: use data.reset_index()"
                    if c in getattr(getattr(data, "index", None), "names", ())
                    else ""
                )
            )
        if T.missing(T.column(data, c)).any():
            raise ValueError(f"column {c!r} has missing values; drop those rows first")
    T.settled(data, cols)
    blocks, words = T.block_codes(data, keep_together)
    strata = None if within is None else T.block_codes(data, within)[0]
    return cols, T.Scramble(data, cols, blocks, words, strata, outcome), strata


def _measured(analysis, calls, data, scr, keep_together, within, rng, ask=_p):
    """The column that was measured, from a fitted model's formula or by trying."""
    raw = analysis.values() if isinstance(analysis, dict) else [analysis]
    skip = {*scr.cols, *scr.also, *(k for k in (keep_together, within) if isinstance(k, str))}
    return _model_outcome(raw, data) or _find_outcome(calls, data, skip, rng, scr.main, ask)


class _Stage:
    """The scenes to run analyses in: the table itself, tables with nothing to find, and tables with other blocks kept whole."""

    REAL, NULL, OTHER = range(3)

    def __init__(self, data, scr, plant, cols, strata, rng, seed, change=None):
        self.flat = flat = (change.flat if change else plant.without_effect)(data, scr, rng)
        self.options = _candidates(flat, scr, cols, plant.form, strata, rng)
        self.found = found = sorted((o for o in self.options if o[3] <= 0.01), key=lambda o: o[3])[:5]
        where = dict(plant=change or plant, seed=(seed,))
        scenes = [Scene(scr, data, **where), Scene(scr, plant.nothing_to_find(data, scr, rng, flat), **where)]
        scenes += [Scene(f[2], plant.nothing_to_find(data, f[2], rng, flat), **where) for f in found]
        self.blocks, self.LOW = scr.n_blocks < scr.n, None
        if self.blocks:
            shake = O.Shake(flat, plant, scr, rng, raw=data)
            if plant.kind in ("flip", "recode"):  # words lose more than that when an effect is taken out of them
                scenes[self.NULL] = Scene(scr, shake, shake.middle, **where)
            self.LOW = len(scenes)
            scenes += [Scene(scr, shake, amount, **where) for amount in (*shake.span, shake.middle)]
        self.scenes = scenes

    def groupings(self, res, tallies):
        """Blocks that turn out to matter though nothing kept them together. ``tallies(scene)`` gives one tally for each result."""
        kept, out = {f[0]: f for f in self.found}, []
        seen = {
            f[0]: (lambda k, b=f[2].block: _inside(b, kept[k][2].block), tallies(w))
            for w, f in enumerate(self.found, self.OTHER)
        }
        for k, worse in _missed(seen, dict.fromkeys(seen, [r.tally for r in res]), [r.status for r in res]):
            _, words, s, chance = kept[k]
            rates, before = {res[j].name: seen[k][1][j].rate() for j in worse}, {res[j].name: res[j].rate for j in worse}
            out.append(Grouping(k, words, rates, before, chance, s.kind == "labels"))
        return out


def _is_many(data):
    """Is this a collection of tables, not one table?"""
    parts = list(data.values()) if isinstance(data, dict) else data if isinstance(data, (list, tuple)) else []
    return bool(parts) and all(isinstance(t, dict) or hasattr(t, "columns") for t in parts)


def check_analysis(
    analysis,
    data,
    no_effect,
    keep_together=None,
    *,
    by=None,
    within=None,
    outcome=None,
    effect=None,
    get=None,
    runs=None,
    seconds=60.0,
    sensitivity=True,
    seed=0,
    workers=None,
):
    """Check a whole analysis on your own table.

    The link between ``no_effect`` and the rest of the table is broken by scrambling, so there is nothing left to find,
    and the analysis is run again from start to finish. Then known changes are planted to see what it can find.

    Parameters
    ----------
    analysis : function that takes the table and returns a p-value (or anything a p-value can be found in), or a
        dict of several, ``{"name": function}``, to compare.
    data : pandas DataFrame, or dict of equally long arrays. To check many tables, give a dict ``{"name": table}``.
    no_effect : column (or columns, scrambled together) whose effect the analysis tests: a treatment, a period, a
        date for a trend, a measured quantity.
    keep_together : which rows must move as one block because they are not separate evidence: a column (``"site"``), several
        columns, ``"year"``, ``"month"`` or ``"day"`` when the table has one date column, or one value per row.
        When left out, single rows are scrambled, and the table is searched for blocks you may have missed.
    by : split the table by this column (or columns) and analyse every part on its own, for example every clinic. Gives
        one verdict on the analysis over all of them, and a fair p-value for each.
    within : scramble only inside each value of this column, for example inside each site. All sites are still one analysis.
    outcome : the column that is measured: numbers, text such as ``"<0.01"``, yes/no, or categories. Worked out from
        behaviour when possible.
    effect : how a planted change acts on numbers: ``"multiply"`` (a percentage), ``"add"`` (standard deviations) or
        ``"flip"`` (0 and 1). Chosen from the data when omitted.
    runs : number of scrambled copies. By default as many as fit in about ``seconds``, from 100 to 2000.
    sensitivity : set False to skip the planted changes.

    Returns
    -------
    AnalysisReport, or a ManyReport when there are many tables.
    """
    if by is not None or _is_many(data):
        from .many import check_many

        return check_many(
            analysis, data, no_effect, keep_together, by=by, within=within, outcome=outcome, effect=effect, get=get,
            runs=runs, seconds=seconds, sensitivity=sensitivity, seed=seed, workers=workers,
        )
    t0 = time.time()
    labels, calls = _prepare(analysis, get, no_effect)
    if not calls:
        raise ValueError("no analysis given")
    rng = np.random.default_rng([seed, 0, 1])
    cols, scr, strata = _scrambler(data, no_effect, keep_together, within)
    with quiet():
        reported = [_p(c, data) for c in calls]
    if all(why for _, why in reported):
        raise ValueError(f"the analysis gives no p-value for the table as it is: {reported[0][1]}")
    inferred = outcome is None
    if inferred:
        outcome = _measured(analysis, calls, data, scr, keep_together, within, rng)
    elif outcome not in T.names(data):
        raise ValueError(f"no column called {outcome!r}")
    scr = _scrambler(data, no_effect, keep_together, within, outcome)[1]
    plant = O.Plant(data, outcome, scr, effect)
    with quiet():
        t1, trial = time.perf_counter(), []
        for i in range(4):
            d = scr.draw(np.random.default_rng([seed, 2, i]))
            trial.append([_p(c, d)[0] for c in calls])
        cost = (time.perf_counter() - t1) / 4
        for i in range(20 if cost < 1 else 4):
            d = scr.draw(np.random.default_rng([seed, 3, i]))
            trial.append([_p(c, d)[0] for c in calls])
            if np.all(np.nanmax(trial, axis=0) - np.nanmin(trial, axis=0) > 1e-12):
                break
    dead = [
        n
        for n, col in zip(labels, np.array(trial).T)
        if not np.all(np.isnan(col)) and np.nanmax(col) - np.nanmin(col) <= 1e-12
    ]
    if dead:
        raise ValueError(
            f"scrambling {cols[0]!r} never changed the answer of {dead[0]!r}. Does it read that column, or work "
            "the same thing out from another one? List every column that carries it in no_effect="
        )

    stage = _Stage(data, scr, plant, cols, strata, rng, seed)
    flat, options, found, blocks = stage.flat, stage.options, stage.found, stage.blocks
    REAL, NULL, LOW = stage.REAL, stage.NULL, stage.LOW
    lab = _Lab(calls, stage.scenes, workers, cost)
    share = 2 + blocks + 0.5 * len(found) + 1.5 * bool(sensitivity)
    if runs is None:
        runs = int(np.clip(0.9 * seconds * lab.workers / max(cost, 1e-6) / share, 100, 2000))
        need = runs * share * cost / lab.workers
        if need > 3 * seconds:
            warnings.warn(
                f"one run of the analysis takes {cost:.1f} s, so this check needs about {need / 60:.0f} minutes",
                stacklevel=2,
            )
    half = max(100, runs // 2)
    with lab:
        p, real = lab.pvalues(runs, NULL), lab.pvalues(runs, REAL)
        res = [
            Checked(n, _tally(p[:, j], lab.why), reported[j][0], _fair(real[:, j], reported[j][0]), _cut(p[:, j]))
            for j, n in enumerate(labels)
        ]
        rep = AnalysisReport(T.n_rows(data), cols, outcome, inferred, scr, plant, res, runs, keep_together)
        rep.looked_at, rep.nested = [o[0] for o in options], [o[0] for o in options if o[2].kind == "labels"]
        near = _neighbours(flat, scr, plant.form, rng)
        rep.neighbours = near[:2] if near and near[2] <= 0.01 else None
        if len(res) > 1:
            rep.pick_best = _tally(np.where(np.isnan(p), 1.0, p).min(axis=1))
        if blocks:
            for r, lo, hi in zip(res, lab.pvalues(half, LOW).T, lab.pvalues(half, LOW + 1).T):
                r.low, r.high = _tally(lo), _tally(hi)
        rep.groupings = stage.groupings(res, lambda w: [_tally(c) for c in lab.pvalues(half, w).T])
        if sensitivity and scr.log10_count() >= math.log10(20) and time.time() - t0 < 4 * seconds:
            few = int(np.clip(runs // 5, 50, 400))
            # The table with its effect taken out has slightly too little difference between blocks, so use the best guess.
            scene = LOW + 2 if blocks else NULL
            for j, r in enumerate(res):
                if r.name in rep.sound:  # for the others, an estimate proved too rosy to be worth giving
                    r.detects, r.curve = _smallest(
                        lambda size: float(np.mean(lab.pvalues(few, scene, size, [j]) <= ALPHAS[0])), O.SIZES[plant.kind]
                    )
    rep.seconds = time.time() - t0
    return rep


def repair_analysis(analysis, no_effect, keep_together=None, *, within=None, get=None, B=999, seed=0):
    """Make a whole analysis honest without changing its code.

    Returns a function of the table that gives the fair p-value: the share of scrambled copies on which the analysis does
    at least as well as on the real table. It is as good as the claim behind ``keep_together``: that whole blocks could
    equally well have traded places if ``no_effect`` really had no effect.
    """
    call = _prepare(analysis, get, no_effect)[1][0]

    def fair(data):
        s = _scrambler(data, no_effect, keep_together, within)[1]
        with quiet():
            p0, why = _p(call, data)
            if why:
                raise ValueError(f"the analysis gives no p-value for this table: {why}")
            return _fair(np.array([_p(call, s.draw(np.random.default_rng([seed, i])))[0] for i in range(B)]), p0)

    functools.update_wrapper(fair, analysis, updated=())
    return fair
