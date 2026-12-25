"""Does the confidence interval of a whole analysis, run on your own table, contain the truth as often as it says?"""

from __future__ import annotations

import functools
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import analysis as A
from . import outcome as O
from . import table as T
from .adapt import NoPValue, extract_interval
from .engine import CallTimeout, Tally, _time_limit, evidence_below, quiet

#: The parts of a table that carry results hidden behind a limit, such as "<0.01", while rows change places.
_HIDDEN, _EDGE = "\0hidden", "\0edge"
EXACT = 1e-3


def _same(v):
    return v


def _logit(p):
    return math.log(p / (1 - p))


#: How a change acts (kind) and how an analysis can express it: words, the scale on which the two are proportional, and the way back.
SCALES = {
    ("add", "difference"): (_same, _same),
    ("multiply", "ratio"): (np.log, np.exp),
    ("multiply", "percent"): (lambda v: np.log1p(v / 100), lambda v: 100 * np.expm1(v)),
    ("multiply", "fraction"): (np.log1p, np.expm1),
    ("multiply", "log ratio"): (_same, _same),
    ("risk", "difference"): (_same, _same),
    ("risk", "percentage points"): (lambda v: v / 100, lambda v: 100 * v),
    ("odds", "odds ratio"): (np.log, np.exp),
    ("odds", "log odds ratio"): (_same, _same),
    ("share", "ratio"): (np.log, np.exp),
    ("share", "percent"): (lambda v: np.log1p(v / 100), lambda v: 100 * np.expm1(v)),
    ("share", "log ratio"): (_same, _same),
}
MEASURES = tuple(dict.fromkeys(m for _, m in SCALES))
SPANS = {"day": 1.0, "week": 7.0, "month": 365.25 / 12, "year": 365.25, "decade": 3652.5, "hour": 1 / 24, "second": 1 / 86400,
         "nanosecond": 1 / 86400e9}


class Change:
    """Plants a change of known size in the outcome, one that every row of a group shares, so that the truth is known exactly.

    ``kind`` says how: ``add`` a number, ``multiply`` by exp(size), or for yes/no outcomes change the share of yes by a
    difference (``risk``), a ratio (``share``) or an odds ratio (``odds``). With a trend, the change grows evenly from the lowest
    to the highest value of ``no_effect``.
    """

    def __init__(self, data, outcome, scramble, kind, target=None):
        self.plant = O.Plant(data, outcome, scramble, kind if kind in ("add", "multiply") else "flip")
        if target is not None:
            self.plant.target = target
        self.kind, self.form, self.outcome = kind, self.plant.form, outcome
        self.round = kind == "multiply" and self.plant.whole
        y = self.form.read(data)
        positive = kind == "add" and len(self.plant.limits) and np.nanmin(y) > 0  # then "<0.01" lies between 0 and 0.01
        self.bell = O.Plant(data, outcome, scramble, "multiply") if positive else self.plant

    def weight(self, table):
        """How much of the change each row gets. Numbers change around the middle, so that as many stay below a limit as did before."""
        w = self.plant.weight(table)
        return w - w.mean() if self.kind in ("add", "multiply") else w

    def flat(self, data, scramble, rng):
        """The table with its own effect taken out. Like ``Plant.without_effect``, but results below a limit are allowed to rise."""
        if self.kind not in ("add", "multiply") or not len(self.plant.limits):
            return self.plant.without_effect(data, scramble, rng)
        y, edge = self.hidden(self.form.read(data), rng)
        plain = T.with_columns(data, {self.outcome: y})
        new = T.column(O.Plant(plain, self.outcome, scramble, self.kind).without_effect(plain, scramble, rng), self.outcome).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            back = np.log(y / new) if self.kind == "multiply" else y - new
        back = np.mean(back[np.isfinite(back)])
        new = self.seen(new * np.exp(back) if self.kind == "multiply" else new + back, edge)
        return T.with_columns(data, {self.outcome: self.form.write(data, np.floor(new + 0.5) if self.round else new)})

    def _share(self, p, size):
        """Share of yes after a change of ``size`` from ``p``."""
        if self.kind == "odds":
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return 1 / (1 + (1 - p) / p * np.exp(-size))
        return np.clip(p + size if self.kind == "risk" else p * np.exp(size), 0, 1)

    def _flipped(self, y, p, new, rng):
        """Yes and no in ``y`` changed by chance, so that a share ``p`` of yes becomes ``new``."""
        u = rng.random(len(y))
        with np.errstate(divide="ignore", invalid="ignore"):
            up, down = (new - p) / (1 - p), (p - new) / p
        out = np.where((y == 0) & (u < up), 1.0, np.where((y == 1) & (u < down), 0.0, y))
        return np.where(np.isfinite(y), out, y)

    def hidden(self, y, rng):
        """The outcome with a likely value for results at a limit, and the limit of each such row."""
        limits, edge = self.plant.limits, np.full(len(y), np.nan)
        if self.kind not in ("add", "multiply") or not len(limits):
            return y.copy(), edge
        good = np.isfinite(y)
        at = good & np.isin(y, limits)
        edge[at] = y[at]
        level = self.bell.levels_of(y, good, rng)
        return np.where(at, np.exp(level) if self.bell.kind == "multiply" else level, y), edge

    def moved(self, y, w, size, rng, p=None):
        if self.kind == "add":
            return y + size * w
        if self.kind == "multiply":
            return y * np.exp(size * w)
        p = np.nanmean(y) if p is None else p
        return self._flipped(y, p, self._share(p, size * w), rng)

    def seen(self, y, edge):
        """What would be reported: "<0.01" for a result that is still below its limit, and a number for one that rose above it."""
        for x in self.plant.limits:
            up = str(self.form.limits.get(x, "<")).strip()[0] in ">≥"
            y = np.where(edge != x, y, np.minimum(y, x) if up else np.maximum(y, x))
        return y if self.plant.floor is None else np.fmax(y, self.plant.floor)

    def __call__(self, table, size, rng, censored=True):
        if _HIDDEN in T.names(table):
            y, edge = T.column(table, _HIDDEN), T.column(table, _EDGE)
            table = table.drop(columns=[_HIDDEN, _EDGE]) if hasattr(table, "columns") else {
                k: v for k, v in table.items() if k not in (_HIDDEN, _EDGE)}
        else:
            y, edge = self.hidden(self.form.read(table), rng)
        new = self.moved(y, self.weight(table), size, rng) if size else y
        if censored:
            new = self.seen(new, edge)
        if self.round:
            new = np.where(np.isin(new, self.plant.limits), new, np.floor(new + rng.random(len(new))))
        return T.with_columns(table, {self.outcome: self.form.write(table, new)})


class _Without:
    """The table with a change of a given size taken out of it, as if that were the true one: then there is nothing left to find."""

    def __init__(self, data, change, found, flat=None):
        self.data, self.change, self.found = data, change, found  # the size of change that the analysis found
        self.w = change.weight(data)
        self.y = change.form.read(data)
        self.flat = None if flat is None else change.form.read(flat)  # with three or more groups the others have effects too

    def table(self, size, rng):
        c, y = self.change, self.y
        if self.flat is not None:
            y, size = self.flat, size - self.found
        y, edge = c.hidden(y, rng)
        if c.kind in ("add", "multiply"):
            y = c.moved(y, self.w, -size, rng)
        else:
            p = self._now()
            y = c._flipped(y, p, c._share(p, -size * self.w), rng)
        return T.with_columns(self.data, {_HIDDEN: y, _EDGE: edge})

    def _now(self):
        """The share of yes that goes with each row now."""
        y, w = self.y if self.flat is None else self.flat, self.w
        good = np.isfinite(y)
        if not self.change.plant.numeric:
            return np.where(w > 0, np.mean(y[good & (w > 0)]), np.mean(y[good & (w == 0)]))
        lo, hi = 0.0, 1.0  # the share at the start of the trend for which the average is right
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.mean(self.change._share(mid, self.found * w[good])) < np.mean(y[good]) else (lo, mid)
        return self.change._share((lo + hi) / 2, self.found * w)


def _fixed(change, size):
    """The same change whatever size is asked for."""
    return lambda table, _, rng: change(table, size, rng)


@dataclass
class Meaning:
    """What an analysis's interval is about: ``scale(value) = unit * size of the change``."""

    kind: str
    measure: str
    unit: float
    per: str = ""  # "per year"
    target: object = None
    exact: bool = False  # does the whole interval move along with a planted change?
    sure: bool = True  # is the unit one that people use?
    given: bool = False

    def scale(self, v):
        with np.errstate(all="ignore"):
            return np.asarray(SCALES[self.kind, self.measure][0](np.asarray(v, float)), float)

    def back(self, v):
        with np.errstate(all="ignore"):
            return np.asarray(SCALES[self.kind, self.measure][1](np.asarray(v, float)), float)


# --------------------------------------------------------------------------- running
def _ci(call, data, limit=120.0):
    """(estimate, low, high) on a private copy of the table, or NaNs and a reason."""
    gone = np.full(3, np.nan)
    try:
        with _time_limit(limit):
            v = np.array([float(x) for x in call(T.with_columns(data, {}))])
    except (CallTimeout, NoPValue) as e:
        return gone, str(e)
    except Exception as e:
        return gone, f"{type(e).__name__}: {str(e)[:90]}"
    if len(v) != 3 or np.isnan(v[1:]).any():
        return gone, "returned NaN"
    return v, ""


def _one_number(call, data):
    v, why = _ci(call, data)
    return float(np.sum(np.where(np.isfinite(v), v, 0.0))) if not why else math.nan, why


def _on_scale(out, meaning):
    """Estimate, low and high on the scale where changes add up. Without an estimate the middle of the interval takes its place."""
    e, lo, hi = np.moveaxis(meaning.scale(out), -1, 0)
    lo = np.where(np.isnan(lo) & ~np.isnan(out[..., 1]), -np.inf, lo)  # a ratio with a low end of 0 or less
    lo, hi = np.fmin(lo, hi), np.fmax(lo, hi)
    with np.errstate(all="ignore"):
        middle = np.where(np.isinf(lo), hi, np.where(np.isinf(hi), lo, (lo + hi) / 2))
    e = np.where(np.isnan(e) | (e < lo) | (e > hi), middle, e)
    return e, lo, hi


def _halves(e, lo, hi, even=False):
    """Length of each side of the interval. ``even``: at least half of what it would be with the estimate in the middle."""
    with np.errstate(all="ignore"):
        least = np.where(np.isfinite(hi - lo), (hi - lo) / 4, 0.0) if even else 0.0
        return np.fmax(e - lo, least), np.fmax(hi - e, least)


def _stretch(out, meaning, truth, even=False):
    """How many times as wide each interval would have to be, about its own estimate, to reach the truth. Above 1 it misses."""
    e, lo, hi = _on_scale(out, meaning)
    down, up = _halves(e, lo, hi, even)
    with np.errstate(all="ignore"):
        s = np.where(truth > e, (truth - e) / up, np.where(truth < e, (e - truth) / down, 0.0))
        s = np.where((truth > e) & np.isinf(hi) | (truth < e) & np.isinf(lo), 0.0, s)
    return np.where(np.isnan(e), np.nan, np.where(np.isnan(s), np.inf, s))


def _missing_truth(out, meaning, truth, alpha, why=""):
    s = _stretch(out, meaning, truth)
    bad = np.isnan(s)
    return Tally(len(s), [int(np.sum(s > 1 + 1e-9))], int(bad.sum()), why if bad.any() else "", (1.5 * alpha,))


# --------------------------------------------------------------------------- what does the interval measure?
def _units(change, data, measure):
    """Sizes that a unit can have: {words: how much the number moves when the outcome changes by 1 from one end to the other}."""
    logs = {"": 1.0, "log2": 1 / math.log(2), "log10": 1 / math.log(10)} if measure == "log ratio" else {"": 1.0}
    if not change.plant.numeric:
        return {(k, ""): v for k, v in logs.items()}
    lo, hi = change.plant.span
    a = T.column(data, change.plant.main)
    if T.is_date(a):
        days = float((a.max() - a.min()) / np.timedelta64(1, "s")) / 86400
        per = {f"per {k}": v / days for k, v in SPANS.items()}
    else:
        x = change.plant.main
        per = {f"per 1 of {x}": 1 / (hi - lo), f"per standard deviation of {x}": float(a.std()) / (hi - lo),
               f"from the lowest to the highest {x}": 1.0}
        if T.years(a) is not None:
            per = {f"per {k}": v / 365.25 / (hi - lo) for k, v in SPANS.items() if v >= 1}
    return {(k, p): v * u for k, v in logs.items() for p, u in per.items()}


def _strong(change, flat):
    """Two sizes of change that no analysis can overlook."""
    y = change.form.read(flat)
    if change.kind == "add":
        return change.plant.sd, 3 * change.plant.sd
    if change.kind == "multiply":
        return math.log(1.5), math.log(4)
    p = np.nanmean(y)
    to = [p + f * (1 - p) if p < 0.5 else p - f * p for f in (0.35, 0.7)]
    return [{"risk": q - p, "share": math.log(q / p), "odds": _logit(q) - _logit(p)}[change.kind] for q in to]


def _meaning(call, data, outcome, scr, seed, cost, measures):
    """Find out what the interval measures: plant changes in shuffled tables, and see how it follows.

    Returns (Meaning or None, estimates with nothing planted).
    """
    form = O.Outcome(data, outcome)
    y = form.read(data)
    y = y[np.isfinite(y)]
    if form.form == "groups":
        raise ValueError(f"an interval needs an outcome of numbers or of yes and no, and {outcome!r} holds {len(form.levels)} categories")
    words = form.form == "pair" or set(np.unique(y)) <= {0.0, 1.0}
    kinds = ("risk", "share", "odds") if words else ("add", "multiply") if y.min() >= 0 and y.max() > 0 else ("add",)
    if measures is not None:
        kinds = [k for k in kinds if (k, measures) in SCALES]
        if not kinds:
            fit = sorted({m for k, m in SCALES if (k in ("risk", "share", "odds")) == words})
            raise ValueError(f"measures={measures!r} does not suit {outcome!r}. Choose from: {', '.join(fit)}")
    copies = int(np.clip(2.0 / max(cost, 1e-6) / 3, 8 if words else 4, 200 if words else 12))  # yes and no are changed by chance
    targets = [None] if scr.numeric or len(scr.levels) == 2 else scr.levels[:8]
    fits, null = [], None
    for kind in kinds:
        for target in targets:
            change = Change(data, outcome, scr, kind, target)
            flat = change.flat(data, scr, np.random.default_rng([seed, 4]))
            got = []
            sizes = (0.0, *_strong(change, flat))
            for i in range(copies):
                row = []
                for size in sizes:
                    rng = np.random.default_rng([seed, 5, i])
                    np.random.seed(int(rng.integers(2**32 - 1)))
                    d = change(scr.draw(rng, flat), size, rng, censored=False)
                    row.append(_ci(call, d)[0])
                got.append(row)
            got = np.array(got)
            null = got[:, 0] if null is None else null
            for k, measure in SCALES:
                if k != kind or measures not in (None, measure):
                    continue
                m = Meaning(kind, measure, 1.0, target=target, given=measures is not None)
                fit = _fit(m, got, sizes, _units(change, data, measure), words)
                m.exact = m.exact and not len(change.plant.limits)  # results below a limit do not move along
                if fit is not None:
                    fits.append((fit + 0.1 * m.per.startswith("log"), m))  # few people report log2 or log10
    fits.sort(key=lambda f: f[0])
    if words and measures is None and len(fits) > 1 and fits[1][0] - fits[0][0] < 0.04:
        return None, null  # too close to call
    return (fits[0][1] if fits else None), null


def _fit(m, got, sizes, units, words):
    """Set the unit of ``m`` and say how badly the interval follows the change (0 is perfectly), or None if it does not."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        three = np.stack(_on_scale(got, m), axis=-1)  # copies, sizes, (estimate, low, high)
        steps = (three[:, 1:] - three[:, :1]) / np.array(sizes[1:])[None, :, None]
        e = steps[..., 0]
        if np.mean(np.isfinite(e)) < 0.7:
            return None
        at = np.array([np.median(c[np.isfinite(c)]) for c in e.T])
        unit = float(np.mean(at))
        if unit == 0 or not np.isfinite(unit) or np.any(np.sign(at) != np.sign(unit)):
            return None
        near = min(units, key=lambda u: abs(math.log(abs(unit) / units[u])))
        off = abs(math.log(abs(unit) / units[near]))
        spread = float(np.nanquantile(np.abs(e - unit), 0.8) / abs(unit))
        curved = float(np.ptp(at) / abs(unit))
        ends = steps[np.isfinite(three).all(axis=(1, 2))]
        m.exact = len(ends) >= 3 and float(np.max(np.abs(ends / unit - 1))) < EXACT
    same = abs(math.log(abs(unit) / (0.5 * units[near]))) < 0.01 and spread < 0.01  # groups coded as -1 and 1
    if off < math.log(1.3 if words else 1.15) or m.given:
        m.unit, m.per = math.copysign(units[near], unit), " ".join(k for k in near if k)
    elif same:
        m.unit, m.per = math.copysign(0.5 * units[near], unit), "half of it"
    elif words:
        return None
    else:
        m.unit, m.sure = unit, False
    m.exact = m.exact and abs(unit / m.unit - 1) < 5 * EXACT
    if words:
        return off + curved
    if m.sure:
        return None if (spread > 0.35 or curved > 0.25) and not m.given else spread + curved
    return None if spread > 0.15 or curved > 0.05 else 0.3 + spread + curved  # a correlation, for example, does not keep up


# --------------------------------------------------------------------------- the report
@dataclass
class Interval(A.Judged):
    """How often the interval of one analysis contains the truth on tables like this one."""

    name: str
    reported: tuple  # estimate, low and high on the real table
    meaning: Meaning | None
    tally: Tally  # how often the interval misses the truth when there is nothing to find
    alpha: float
    low: Tally | None = None
    high: Tally | None = None
    planted: dict = field(default_factory=dict)  # size of change -> Tally
    finds: float | None = None  # share of a large planted change that it reports, on average
    fair: tuple | None = None  # every change that shuffling cannot rule out
    stretch: float = math.nan  # how many times as wide the interval would have to be
    compared: object = None  # the group in which changes are planted
    yes_no: bool = False

    @property
    def status(self):
        """``sound``, ``misses`` (too often), ``unclear`` (this table cannot tell) or ``no answer``."""
        s = super().status
        if s != "no answer" and any(t.fail_evidence() >= A.SURE + math.log(len(self.planted)) for t in self.planted.values()):
            return "misses"
        return "misses" if s == "false alarms" else s

    @property
    def contains(self):
        """How often it contains the truth: with nothing to find, or for the planted change that it does worst on."""
        return 1 - max([self.rate, *(t.rate() for t in self.planted.values())])

    @property
    def range(self):
        lo, hi = self.interval
        worst = 1 - self.contains
        return 1 - max(hi, worst), 1 - (max(lo, worst) if worst > hi else lo)

    @property
    def wide(self):
        """Is it much wider than it needs to be?"""
        sure = evidence_below(self.tally.hits[0], self.tally.n, self.alpha / 2)  # it misses half as often as it may, or less
        return self.status == "sound" and self.stretch < 0.75 and sure > A.SURE


@dataclass
class IntervalReport:
    rows: int
    no_effect: list
    outcome: str
    inferred: bool
    scramble: T.Scramble
    form: O.Outcome
    results: list
    runs: int
    level: float
    keep_together: object = None
    groupings: list = field(default_factory=list)
    looked_at: list = field(default_factory=list)
    nested: list = field(default_factory=list)
    neighbours: tuple | None = None
    seconds: float = 0.0

    __getitem__ = A.AnalysisReport.__getitem__
    sound = A.AnalysisReport.sound
    ok = A.AnalysisReport.ok

    @property
    def best(self):
        """The sound analysis with the narrowest interval, or None. Only intervals that measure the same thing can be compared."""
        r = [r for r in self.results if r.name in self.sound and r.meaning]
        if not r or len({(x.meaning.kind, x.meaning.measure, abs(x.meaning.unit)) for x in r}) > 1:
            return None
        return min(r, key=lambda x: x.reported[2] - x.reported[1]).name

    def text(self):
        from .report import interval_text

        return interval_text(self)

    __str__ = __repr__ = text

    def to_dict(self):
        from .report import interval_dict

        return interval_dict(self)


# --------------------------------------------------------------------------- the check
def _typical(out, meaning, truth):
    """What the analysis usually reports when ``truth`` is the true change: less, if it flattens changes. It is ``truth`` itself unless
    the difference is clearly more than luck."""
    e = _on_scale(out, meaning)[0]
    e = e[np.isfinite(e)]
    if meaning.exact or len(e) < 20:
        return truth
    lo, mid, hi = np.quantile(e, [0.159, 0.5, 0.841])
    off, luck = mid - truth, 3 * 1.25 * (hi - lo) / 2 / math.sqrt(len(e))
    return truth + math.copysign(max(abs(off) - luck, 0.0), off)


def _fair_intervals(calls, res, data, changes, scr, flat, alpha, runs, workers, cost, seed):
    """Set ``fair`` for every result: all changes that would not make its own interval look odd among shuffled tables.

    To judge a change, it is taken out of the table, the table is shuffled, and the change is put back in. If it were the true one,
    the interval of the real table would miss it by about as much as the intervals of those tables do. This holds for any
    analysis, as long as blocks could have changed places and every row of a group shares the change. For an analysis that flattens
    changes, the distance is taken from what it usually reports for such a change.
    """
    ends = []  # one search for each result and side
    for j, r in enumerate(res):
        m = r.meaning
        if m is None or r.status == "no answer":
            continue
        e, lo, hi = (float(v) for v in _on_scale(np.array(r.reported), m))
        if not np.isfinite([e]).all() or hi <= lo:
            continue
        found = e / m.unit
        without = _Without(data, changes[m.kind, m.target], found, flat[m.kind] if len(scr.levels) > 2 and not scr.numeric else None)
        for side, half in zip((-1, 1), map(float, _halves(e, lo, hi, True))):
            ends.append(dict(j=j, side=side, half=half, e=e, m=m, without=without, seen=[], at=max(r.stretch, 0.3)))
    for end in ends:
        if not np.isfinite(end["half"]) or end["half"] <= 0:
            end["at"], end["done"] = (math.inf if end["half"] > 0 else math.nan), True
    rank = math.ceil((runs + 1) * (1 - alpha) - 1e-9)
    for _ in range(9):
        todo = [x for x in ends if not x.get("done")]
        if not todo or rank > runs:
            break
        scenes = []
        for x in todo:
            size = (x["e"] + x["side"] * x["at"] * x["half"]) / x["m"].unit
            scenes.append(A.Scene(scr, x["without"], size, _fixed(changes[x["m"].kind, x["m"].target], size), (seed, 7)))
        with A._Lab(calls, scenes, workers, cost, _ci, (3,)) as lab:
            for w, x in enumerate(todo):
                truth = x["e"] + x["side"] * x["at"] * x["half"]
                out = lab.each(runs, [w], 1.0, [x["j"]])[0][:, 0]
                aim = _typical(out, x["m"], truth)
                s = _stretch(out, x["m"], aim, True)  # a side of almost no length would say nothing
                q = float(np.sort(np.where(np.isnan(s), np.inf, s))[rank - 1])
                x["seen"].append((x["at"], q + x["side"] * (truth - aim) / x["half"]))  # as far as it lies from the change itself
                _next(x)
    for j, r in enumerate(res):
        mine = {x["side"]: x for x in ends if x["j"] == j}
        if len(mine) == 2 and all(x.get("done") and x["at"] == x["at"] for x in mine.values()):
            m = r.meaning
            two = sorted(float(m.back(x["e"] + side * x["at"] * x["half"])) for side, x in mine.items())
            r.fair = tuple(two)
            known = [x["at"] for x in mine.values() if np.isfinite(x["at"])]
            r.stretch = float(np.mean(known)) if known else r.stretch


def _next(x):
    """One step towards the point where an interval of this table would have to be exactly as wide as those of 95% of shuffled ones."""
    (at, q), seen = x["seen"][-1], x["seen"]
    if not np.isfinite(q) or q > 200:
        x["at"], x["done"] = math.nan, True  # no change can be ruled out
        return
    if abs(q - at) <= 1e-7 * at:  # the table is among the most extreme arrangements, but there are too few to call that odd: still inside
        q = at * 1.02
        seen[-1] = at, q
        if all(s[1] > s[0] for s in seen):
            x["at"] = 6 * at
            return
    if abs(q - at) <= 0.01 * at:
        x["at"], x["done"] = (at + q) / 2, True
        return
    below, above = [s for s in seen if s[1] > s[0]], [s for s in seen if s[1] <= s[0]]
    if below and above:
        (a, qa), (b, qb) = max(below), min(above)
        x["at"] = a + (b - a) * (qa - a) / ((qa - a) + (b - qb))
        if b - a <= 0.02 * b or len(seen) >= 8:
            x["done"] = True
        return
    if len(seen) == 1:
        x["at"] = max(q, 0.2 * at)
        return
    (a, qa), (b, qb) = seen[-2:]
    slope = (qb - qa) / (b - a)
    x["at"] = float(np.clip(b + (qb - b) / (1 - slope) * 1.05 if slope < 0.95 else 3 * b, 0.2 * b, 5 * b))


def check_interval(
    analysis,
    data,
    no_effect,
    keep_together=None,
    *,
    within=None,
    outcome=None,
    measures=None,
    level=0.95,
    get=None,
    runs=None,
    seconds=60.0,
    seed=0,
    workers=None,
):
    """Check the confidence interval of a whole analysis on your own table.

    Changes of a known size are planted in shuffled copies of the table, and the analysis is run on each. The share of
    intervals that contain the planted change should be ``level``. The report also gives a fair interval: every change that
    shuffling cannot rule out.

    Parameters
    ----------
    analysis : function that takes the table and returns ``(low, high)``, ``(estimate, low, high)``, or a result in which an
        interval can be found, such as a fitted model. Or a dict of several, ``{"name": function}``, to compare.
    data, no_effect, keep_together, within, outcome : as in ``check_analysis``.
    measures : what the interval is about, one of ``"difference"``, ``"ratio"``, ``"percent"``, ``"fraction"``, ``"log ratio"``,
        ``"percentage points"``, ``"odds ratio"`` or ``"log odds ratio"``. Also for slopes: a slope is a difference for each unit
        of time. Worked out by planting changes when omitted.
    level : what the interval promises, 0.95 unless you say otherwise.
    runs : number of shuffled copies. By default as many as fit in about ``seconds``, from 400 to 2000.

    Returns
    -------
    IntervalReport
    """
    if A._is_many(data):
        raise ValueError("check_interval takes one table at a time")
    if not 0.5 <= level < 1:
        raise ValueError("level is the share of intervals that should contain the truth, such as 0.95")
    if measures is not None and measures not in MEASURES:
        raise ValueError(f"measures must be one of {', '.join(MEASURES)}")
    t0, alpha = time.time(), 1 - level
    labels, calls = A._prepare(analysis, get, no_effect, functools.partial(extract_interval, level=level))
    if get is not None:
        calls = [functools.partial(lambda f, d: extract_interval(f(d), level=level), f) for f in calls]
    if not calls:
        raise ValueError("no analysis given")
    rng = np.random.default_rng([seed, 0, 1])
    cols, scr, strata = A._scrambler(data, no_effect, keep_together, within)
    with quiet():
        reported = [_ci(c, data) for c in calls]
    if any(why for _, why in reported):
        j = next(j for j, (_, why) in enumerate(reported) if why)
        raise ValueError(f"{'the analysis' if len(labels) == 1 else repr(labels[j])} gives no interval for the table as it is: {reported[j][1]}")
    inferred = outcome is None
    if inferred:
        outcome = A._measured(analysis, calls, data, scr, keep_together, within, rng, _one_number)
    elif outcome not in T.names(data):
        raise ValueError(f"no column called {outcome!r}")
    scr = A._scrambler(data, no_effect, keep_together, within, outcome)[1]
    with quiet():
        t1, trial = time.perf_counter(), []
        for i in range(4):
            d = scr.draw(np.random.default_rng([seed, 2, i]))
            trial.append([_one_number(c, d)[0] for c in calls])
        cost = (time.perf_counter() - t1) / 4
        found = [_meaning(c, data, outcome, scr, seed, cost, measures) for c in calls]
    for name, (m, null) in zip(labels, found):
        _about_the_effect(repr(name) if len(labels) > 1 else "it", m, null, cols[0])
    meanings = [m for m, _ in found]
    kinds = list(dict.fromkeys((m.kind, m.target) if m else None for m in meanings))
    usual = next((k for k in kinds if k), ("add" if O.Outcome(data, outcome).form == "number" else "risk", None))
    changes = {k: Change(data, outcome, scr, *k) for k in kinds if k} or {usual: Change(data, outcome, scr, *usual)}
    form = next(iter(changes.values())).form
    stages = {}
    for key, change in changes.items():
        stages[key] = A._Stage(data, scr, change.plant, cols, strata, np.random.default_rng([seed, 0, 1]), seed, change)
    blocks = scr.n_blocks < scr.n
    inexact = any(m and not m.exact for m in meanings)
    share = 1 + blocks + 0.5 * max(len(s.found) for s in stages.values()) + 2 * inexact + 5
    if runs is None:
        jobs = A._workers(workers)
        runs = int(np.clip(0.9 * seconds * jobs / max(cost, 1e-6) / share, 400, 2000))
        if runs * share * cost / jobs > 3 * seconds:
            warnings.warn(f"one run of the analysis takes {cost:.1f} s, so this check needs about "
                          f"{runs * share * cost / jobs / 60:.0f} minutes", stacklevel=2)
    half = max(100, runs // 2)
    res = [None] * len(calls)
    rep = IntervalReport(T.n_rows(data), cols, outcome, inferred, scr, form, res, runs, level, keep_together)
    regroup = {}
    for key, stage in stages.items():
        mine = [j for j, m in enumerate(meanings) if (m and (m.kind, m.target) == key) or (m is None and key == usual)]
        with A._Lab(calls, stage.scenes, workers, cost, _ci, (3,)) as lab:
            def tallies(scene, n, size=0.0, sizes=None):
                out = lab.pvalues(n, scene, size, mine)
                return [_missing_truth(out[:, i], *_truth(meanings[j], nulls[j], size), alpha, lab.why) for i, j in enumerate(mine)], out

            nulls = {j: _nothing(found[j][1]) for j in mine}
            now, out = tallies(stage.NULL, runs)
            for i, j in enumerate(mine):
                m, zero = _truth(meanings[j], nulls[j], 0.0)
                res[j] = Interval(labels[j], tuple(float(v) for v in reported[j][0]), meanings[j], now[i], alpha)
                res[j].compared, res[j].yes_no = changes[key].plant.target, changes[key].kind not in ("add", "multiply")
                s = _stretch(out[:, i], m, zero)
                res[j].stretch = float(np.quantile(np.where(np.isnan(s), np.inf, s), level, method="higher"))
            if blocks:
                lows, highs = tallies(stage.LOW, half)[0], tallies(stage.LOW + 1, half)[0]
                for i, j in enumerate(mine):
                    res[j].low, res[j].high = lows[i], highs[i]
            for g in stage.groupings([res[j] for j in mine], lambda w: tallies(w, half)[0]):
                if g.by in regroup:
                    regroup[g.by].rates.update(g.rates)
                    regroup[g.by].before.update(g.before)
                else:
                    regroup[g.by] = g
            for i, j in enumerate(mine):
                if meanings[j] and meanings[j].sure and not meanings[j].exact and res[j].status != "no answer":
                    _plant(res[j], lab, stage, out[:, i], j, half, changes[key], alpha)
    rep.groupings = list(regroup.values())
    stage = stages[usual]
    rep.looked_at, rep.nested = [o[0] for o in stage.options], [o[0] for o in stage.options if o[2].kind == "labels"]
    near = A._neighbours(stage.flat, scr, form, rng)
    rep.neighbours = near[:2] if near and near[2] <= 0.01 else None
    if scr.log10_count() >= math.log10(1 / alpha):
        flats = {k[0]: s.flat for k, s in stages.items()}
        n = int(np.clip(half, 199, 999))
        _fair_intervals(calls, res, data, changes, scr, flats, alpha, n, workers, cost, seed)
    rep.seconds = time.time() - t0
    return rep


#: A stand-in for analyses whose number could not be tied to a change in the outcome.
_PLAIN = Meaning("add", "difference", 1.0)


def _nothing(null):
    """The number that means "no effect" for an interval that follows no known scale: 0, 1 or one half."""
    e = _on_scale(null, _PLAIN)[0]
    e = e[np.isfinite(e)]
    if not len(e):
        return 0.0
    options = [0.0] if (e < 0).any() else [1.0, 0.5, 0.0]
    return min(options, key=lambda c: abs(np.median(e) - c))


def _truth(meaning, nothing, size):
    """(what the numbers mean, the true value) for a planted change of ``size``."""
    return (_PLAIN, nothing) if meaning is None else (meaning, meaning.unit * size)


def _about_the_effect(name, m, null, main):
    """Stop when the interval is about something else, such as the average of one group."""
    if m is None:
        m, zero = _PLAIN, _nothing(null)
    else:
        zero = 0.0
    e, lo, hi = _on_scale(null, m)
    ok = np.isfinite(e)
    if ok.sum() < 4:
        return
    off, wide = np.median(e[ok]) - zero, np.median((hi - lo)[ok])
    if np.isfinite(wide) and abs(off) > 2 * wide and np.all(np.sign(e[ok] - zero) == np.sign(off)):
        raise ValueError(f"this does not look like an interval for the effect of {main!r}. With nothing to find, {name} still gives about "
                         f"{float(m.back(np.median(e[ok]))):.3g}. Return the interval for a difference, ratio or slope")


def _sizes(r, null, change, y):
    """Changes worth planting: a small one, just visible with an interval of this width, and a large one that can still happen."""
    m = r.meaning
    _, lo, hi = _on_scale(null, m)
    half = (hi - lo) / 2
    half = half[np.isfinite(half)]
    just = 1.5 * float(np.median(half)) / abs(m.unit) if len(half) else 0.0
    if change.kind in ("risk", "share", "odds"):
        return (just, 4 * just / 1.5) if just > 0 else (0.5, 2.0)
    y = change.hidden(y, np.random.default_rng(0))[0]
    if change.kind == "multiply":
        y = np.log(y[y > 0])
    y = y[np.isfinite(y)]
    low, high = np.quantile(y, [0.159, 0.841])
    spread = (high - low) / 2 or y.std()  # one standard deviation, not counting wild values
    own = abs(float(_on_scale(np.array(r.reported), m)[0]) / m.unit)
    large = min(max(1.5 * spread, own if own == own else 0.0), 4 * spread)
    return (just if 0 < just < 0.75 * large else large / 3), large


def _plant(r, lab, stage, null, j, runs, change, alpha):
    """Try planted changes of several sizes, for an interval that does not simply move along with a change."""
    m, y = r.meaning, change.form.read(stage.flat)
    small, large = _sizes(r, null, change, y)
    for size in (-large, -small, small, large):
        main = abs(size) == large
        if change.kind in ("risk", "share", "odds"):  # keep the share of yes away from 0 and 1
            p = float(np.nanmean(y))
            ends = [max(0.05, p / 4), min(0.95, 1 - (1 - p) / 4)]
            size = float(np.clip(size, *[{"risk": q - p, "share": math.log(q / p), "odds": _logit(q) - _logit(p)}[change.kind] for q in ends]))
        out = lab.pvalues(runs, stage.NULL, size, [j])[:, 0]
        r.planted[size] = _missing_truth(out, m, m.unit * size, alpha, lab.why)
        e = _on_scale(out, m)[0]
        e = e[np.isfinite(e)] / (m.unit * size)
        if len(e) > 20 and main:
            low, middle, high = np.quantile(e, [0.5 - 1.5 / math.sqrt(len(e)), 0.5, 0.5 + 1.5 / math.sqrt(len(e))])  # 99.7% sure
            if (high < 0.9 or low > 1.1) and (r.finds is None or abs(middle - 1) > abs(r.finds - 1)):
                r.finds = float(middle)
