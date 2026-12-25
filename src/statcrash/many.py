"""Many tables of the same kind, such as one for every clinic: one verdict on the analysis, and a fair answer for each table.

One small table says little about how much its blocks differ, so a check of it is often unclear. Together the tables do.
"""

from __future__ import annotations

import copy
import math
import multiprocessing as mp
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import analysis as A
from . import outcome as O
from . import table as T
from .engine import ALPHAS, LIMITS, Tally, quiet

#: Shuffles for the fair p-value: every table gets the first number, and those that are not settled by then go on.
STAGES = (199, 999, 4999, 19999)


@dataclass
class OneTable:
    """What was found in one of the tables. The dicts have one entry for each analysis."""

    name: str
    rows: int
    blocks: int
    log10_arrangements: float
    reported: dict  # p-value the analysis gives
    fair: dict  # share of shuffled copies at least as striking
    allowed: dict = field(default_factory=dict)  # fair p-value after allowing for the number of tables


@dataclass
class ManyReport:
    """One analysis, or several, checked on many tables. ``results`` holds the verdicts over all tables together."""

    no_effect: list
    outcome: str
    inferred: bool
    unit: str  # what a block is called
    plant: O.Plant
    results: list
    tables: list
    runs: int  # shuffled copies of every table
    shuffles: int  # most shuffled copies used for a fair p-value
    keep_together: object = None
    also: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (name, reason)
    groupings: list = field(default_factory=list)
    looked_at: list = field(default_factory=list)
    nested: list = field(default_factory=list)
    neighbours: tuple | None = None
    pick_best: Tally | None = None
    odd: dict = field(default_factory=dict)  # analysis -> (names of tables, rate) where it is much worse than elsewhere
    seconds: float = 0.0

    __getitem__ = A.AnalysisReport.__getitem__
    sound = A.AnalysisReport.sound
    ok = A.AnalysisReport.ok
    best = A.AnalysisReport.best

    @property
    def main(self):
        """The analysis to go by: the best one, any sound one, or the one closest to sound."""
        order = {"sound": 0, "unclear": 1, "false alarms": 2, "no answer": 3}
        name = self.best or next(iter(self.sound), None)
        return name or min(self.results, key=lambda r: (order[r.status], r.rate)).name

    def table(self, name):
        return next(t for t in self.tables if t.name == str(name))

    def holds_up(self, name=None, level=0.05):
        """Tables in which there is something to find, after allowing for the number of tables."""
        name = name or self.main
        return [t.name for t in sorted(self.tables, key=lambda t: (t.fair[name], t.reported[name])) if t.allowed[name] <= level]

    def rows(self, name=None):
        """One dict per table, ready for ``pandas.DataFrame(report.rows())``."""
        name = name or self.main
        return [
            {"table": t.name, "rows": t.rows, "blocks": t.blocks, "p": t.reported[name], "fair_p": t.fair[name],
             "allowing_for_all_tables": t.allowed[name]}
            for t in self.tables
        ]

    def text(self, most=12):
        from .report import many_text

        return many_text(self, most)

    def __str__(self):
        return self.text()

    __repr__ = __str__  # so that notebooks and R show the report too

    def to_dict(self):
        from .report import many_dict

        return many_dict(self)


# --------------------------------------------------------------------------- the tables
def split(data, by):
    """{name: rows} for every value of ``by``, in the order in which they appear."""
    keys = [by] if isinstance(by, str) else list(by)
    for k in keys:
        if k not in T.names(data):
            raise ValueError(f"no column called {k!r}. The table has: {', '.join(map(str, T.names(data)))}")
        if T.missing(np.asarray(data[k])).any():
            raise ValueError(f"column {k!r} has missing values, so it cannot say which table a row belongs to")
    names = [" / ".join(map(str, v)) for v in zip(*(np.asarray(data[k]).tolist() for k in keys))]
    where = {}
    for i, name in enumerate(names):
        where.setdefault(name, []).append(i)
    return {name: np.array(rows) for name, rows in where.items()}


def _part(data, rows):
    return data.iloc[rows] if hasattr(data, "columns") else {k: np.asarray(v)[rows] for k, v in data.items()}


def allowing_for_many(p):
    """Benjamini and Hochberg's adjustment. Of the tables kept at 0.05, no more than about 1 in 20 are false finds, on average."""
    p = np.asarray(p, float)
    known = np.flatnonzero(~np.isnan(p))
    out, order = np.full(len(p), np.nan), known[np.argsort(p[known], kind="stable")]
    n = len(order)
    if n:
        out[order] = np.minimum(np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1], 1.0)
    return out


def together(p):
    """Fisher's way of putting the evidence of several tables together: one p-value from many."""
    x, m = -float(np.sum(np.log(p))), len(p)
    terms = [k * math.log(max(x, 1e-300)) - math.lgamma(k + 1) - x for k in range(m)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


# --------------------------------------------------------------------------- getting every table ready
@dataclass
class _Ready:
    name: str
    data: object
    scramble: T.Scramble
    plant: O.Plant
    reported: list = None
    null: object = None
    shake: O.Shake | None = None
    options: list = None
    near: tuple | None = None
    cost: float = 0.0
    dead: list = None  # analyses whose answer shuffling never changed


_TODO = None  # inherited by forked workers


def _open(i):
    """Everything about one table that needs no comparison with the others, or the reason why it cannot be used."""
    calls, ready, strata, seed = _TODO
    r = ready[i]
    rng = np.random.default_rng([seed, i, 1])
    with quiet():
        r.reported = [A._p(c, r.data) for c in calls]
        if all(why for _, why in r.reported):
            return f"no p-value: {r.reported[0][1]}"
        t0, trial = time.perf_counter(), []
        for j in range(12):
            d = r.scramble.draw(np.random.default_rng([seed, i, 2, j]))
            trial.append([A._p(c, d)[0] for c in calls])
            r.cost = (time.perf_counter() - t0) / (j + 1)
            r.dead = [len({round(v, 12) for v in col if v == v}) == 1 for col in zip(*trial)]
            if j >= 2 and not any(r.dead):
                break
        if all(r.dead):
            return "shuffling never changed the answer"
        flat = r.plant.without_effect(r.data, r.scramble, rng)
        r.null = r.plant.nothing_to_find(r.data, r.scramble, rng, flat)
        if r.scramble.n_blocks < r.scramble.n:
            r.shake = O.Shake(flat, r.plant, r.scramble, rng, raw=r.data)
        options = A._candidates(flat, r.scramble, r.scramble.cols, r.plant.form, strata[i], rng, 199)
        r.options = [(k, w, s, p, r.plant.nothing_to_find(r.data, s, rng, flat)) for k, w, s, p in options]
        r.near = A._neighbours(flat, r.scramble, r.plant.form, rng, 199)
    return r


def _get_ready(calls, ready, strata, seed, workers):
    global _TODO
    _TODO = (calls, ready, strata, seed)
    workers = min(A._workers(workers), len(ready))
    if workers < 2:
        return [_open(i) for i in range(len(ready))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(_open, range(len(ready)), chunksize=max(1, len(ready) // (8 * workers)))


def _same_scale(ready, outcome, effect):
    """Let a planted change mean the same in every table."""
    kinds = Counter(r.plant.kind for r in ready)
    if effect is None and kinds.keys() - {"recode"} and len(kinds) > 1:
        kinds.pop("flip", None) if len(kinds) > 1 else None  # counts that happen to be 0 and 1 in one table
        kind = kinds.most_common(1)[0][0]
        if kind == "multiply" and min(np.nanmin(r.plant.form.read(r.data)) for r in ready) < 0:
            kind = "add"
        for r in ready:
            if r.plant.kind != kind:
                r.plant = O.Plant(r.data, outcome, r.scramble, kind, r.plant.form)
    first = ready[0].plant
    share = np.sum([r.plant.share for r in ready], axis=0) if first.kind == "recode" else None
    for r in ready:
        if share is not None and not r.plant.form.ordered:
            r.plant.top = int(np.argmax(share))
        if first.target is not None and any(v == first.target for v in r.plant.levels):
            r.plant.target = first.target
    shown = copy.copy(first)  # for the report: a typical table
    shown.sd = float(np.median([r.plant.sd for r in ready]))
    return shown


# --------------------------------------------------------------------------- the check
def check_many(
    analysis, data, no_effect, keep_together=None, *, by=None, within=None, outcome=None, effect=None, get=None, runs=None,
    seconds=60.0, sensitivity=True, seed=0, workers=None,
):
    """``check_analysis`` for many tables. Use it through ``check_analysis(..., by=)``."""
    t0 = time.time()
    labels, calls = A._prepare(analysis, get, no_effect)
    if not calls:
        raise ValueError("no analysis given")
    if by is not None:
        if A._is_many(data):
            raise ValueError("by= splits one table. This is already a collection of tables, so leave by= out")
        rows = split(data, by)
        tables = {name: _part(data, r) for name, r in rows.items()}
    else:
        rows = None
        tables = dict(data) if isinstance(data, dict) else {f"table {i}": t for i, t in enumerate(data, 1)}

    def own(option, name):  # one value per row has to be split along with the table
        named = option is None or isinstance(option, str) or isinstance(option, (list, tuple)) and any(
            isinstance(k, str) and k in T.names(tables[name]) for k in option)
        if named:
            return option
        if rows is None:
            raise ValueError("with a collection of tables, name a column that all of them have")
        return np.asarray(option)[rows[name]]

    rng = np.random.default_rng([seed, 0, 1])
    skipped, ready, strata, inferred = [], [], [], outcome is None
    for name, table in tables.items():
        keep, inside = own(keep_together, name), own(within, name)
        try:
            cols, scr, _ = A._scrambler(table, no_effect, keep, inside)
            if outcome is None:
                outcome = A._measured(analysis, calls, table, scr, keep, inside, rng)
            elif outcome not in T.names(table):
                raise ValueError(f"no column called {outcome!r}")
            cols, scr, s = A._scrambler(table, no_effect, keep, inside, outcome)
            ready.append(_Ready(str(name), table, scr, None))
            strata.append(s)
        except ValueError as e:
            skipped.append((str(name), str(e)))
    if not ready:
        raise ValueError(f"none of the {len(tables)} tables can be checked. The first, {skipped[0][0]!r}: {skipped[0][1]}")
    whole = np.concatenate([np.asarray(r.data[outcome]).astype(object) for r in ready])
    form = O.Outcome(data if by is not None and hasattr(data, "columns") else {outcome: whole}, outcome)
    form = form if form.levels else None  # numbers can be read table by table, but words must mean the same everywhere
    usable, inside = [], []
    for r, s in zip(ready, strata):
        try:
            r.plant = O.Plant(r.data, outcome, r.scramble, effect, form)
            usable.append(r)
            inside.append(s)
        except ValueError as e:
            skipped.append((r.name, str(e)))
    if not usable:
        raise ValueError(f"none of the {len(tables)} tables can be checked. The first, {skipped[0][0]!r}: {skipped[0][1]}")
    shown = _same_scale(usable, outcome, effect)
    opened = _get_ready(calls, usable, inside, seed, workers)
    skipped += [(r.name, o) for r, o in zip(usable, opened) if isinstance(o, str)]
    ready = [o for o in opened if not isinstance(o, str)]
    for j, name in enumerate(labels):
        if all(r.dead[j] for r in ready) and (ready or skipped[-1][1].startswith("shuffling")):
            raise ValueError(
                f"shuffling {cols[0]!r} never changed the answer of {name!r} in any table. Does it read that column, or work "
                "the same thing out from another one? List every column that carries it in no_effect="
            )
    if not ready:
        raise ValueError(f"none of the {len(tables)} tables can be checked. The last, {skipped[-1][0]!r}: {skipped[-1][1]}")

    n, scenes = len(ready), []
    REAL, NULL, LOW, HIGH, MIDDLE, OWN = range(6)
    words = shown.kind in ("flip", "recode")  # these lose too much when an effect is taken out of them
    shakes = [r.shake for r in ready if r.shake is not None]
    amounts = [O.allowed(shakes, k) for k in (0.05, 0.95, 0.5)] if shakes else [0.0] * 3
    place = {}
    for i, r in enumerate(ready):
        where = dict(plant=r.plant, seed=(seed, i))
        place[REAL, i], place[NULL, i], place[OWN, i] = len(scenes), len(scenes) + 1, len(scenes) + 1
        scenes += [A.Scene(r.scramble, r.data, **where), A.Scene(r.scramble, r.null, **where)]
        for which, amount in zip((LOW, HIGH, MIDDLE), amounts):
            place[which, i] = len(scenes) if r.shake else place[NULL, i]
            if r.shake:
                scenes.append(A.Scene(r.scramble, r.shake, amount * r.shake.unit, **where))
        if words:
            place[NULL, i] = place[MIDDLE, i]
    options = {}
    for i, r in enumerate(ready):
        for k, called, s, p, null in r.options:
            options.setdefault(k, []).append((i, called, s, p, null))
    options = {k: v for k, v in options.items() if len(v) >= n / 2}
    alike = {k: together([o[3] for o in v]) for k, v in options.items()}
    suspects = sorted((k for k in options if alike[k] <= 0.01), key=lambda k: alike[k])[:5]
    for k in suspects:
        for i, _, s, _, null in options[k]:
            place[k, i] = len(scenes)
            scenes.append(A.Scene(s, null, plant=ready[i].plant, seed=(seed, i)))

    cost = float(np.mean([r.cost for r in ready]))
    lab = A._Lab(calls, scenes, workers, cost)
    share = 1 + bool(shakes) + 0.5 * len(suspects)
    few = 400 if sensitivity else 0
    if runs is None:
        room = 0.8 * seconds * lab.workers / max(cost, 1e-6) - n * STAGES[0] - 7 * few
        runs = int(np.clip(room / (n * share), max(40, math.ceil(1000 / n)), max(400, math.ceil(2000 / n))))
        need = (n * (runs * share + STAGES[0] + 0.15 * STAGES[1]) + 7 * few) * cost / lab.workers
        if need > 3 * seconds:
            warnings.warn(f"one run of the analysis takes {cost:.2g} s and there are {n} tables, so this check needs about "
                          f"{need / 60:.0f} minutes", stacklevel=3)
    half = max(20, runs // 2)
    everyone = range(n)

    def pooled(arrays, j):
        return A._tally(np.concatenate([a[:, j] for a in arrays]))

    with lab:
        null = lab.each(runs, [place[NULL, i] for i in everyone])
        low = lab.each(half, [place[LOW, i] for i in everyone]) if shakes else None
        high = lab.each(half, [place[HIGH, i] for i in everyone]) if shakes else None
        res = []
        for j, name in enumerate(labels):
            c = A.Checked(name, pooled(null, j), math.nan, math.nan, A._cut(np.concatenate([a[:, j] for a in null])))
            c.tally.error = lab.why if c.tally.failed else ""
            if shakes:
                c.low, c.high = pooled(low, j), pooled(high, j)
            res.append(c)
        rep = ManyReport(cols, outcome, inferred, ready[0].scramble.unit, shown, res, [], runs, STAGES[0], keep_together,
                         ready[0].scramble.also, skipped)
        rep.looked_at = list(options)
        rep.nested = [k for k, v in options.items() if sum(o[2].kind == "labels" for o in v) > len(v) / 2]
        if len(res) > 1:
            rep.pick_best = A._tally(np.concatenate([np.where(np.isnan(a), 1.0, a).min(axis=1) for a in null]))
        near = [r.near for r in ready if r.near]
        if near and together([v[2] for v in near]) <= 0.01 and np.mean([v[1] for v in near]) > 0:
            rep.neighbours = near[0][0], float(np.mean([v[1] for v in near]))
        blocks = {k: {o[0]: o[2].block for o in options[k]} for k in suspects}

        def inside(f):  # in every table that has both
            return lambda k: all(A._inside(b, blocks[k][i]) for i, b in blocks[f].items() if i in blocks[k])

        seen, before = {}, {}
        for k in suspects:
            here = [o[0] for o in options[k]]
            got = lab.each(half, [place[k, i] for i in here])
            seen[k] = inside(k), [pooled(got, j) for j in range(len(res))]
            before[k] = [pooled([null[i] for i in here], j) for j in range(len(res))]
        for k, worse in A._missed(seen, before, [r.status for r in res]):
            rates, was = ({labels[j]: t[k][j].rate() for j in worse} for t in ({k: seen[k][1]}, before))
            rep.groupings.append(A.Grouping(k, options[k][0][1], rates, was, alike[k], options[k][0][2].kind == "labels"))
        _find_odd(rep, ready, lab, [place[OWN, i] for i in everyone], amounts[2], rng)
        rep.tables, rep.shuffles = _fair_for_each(lab, ready, labels, [place[REAL, i] for i in everyone], t0, seconds)
        if few and time.time() - t0 < 4 * seconds:
            middle, each = [place[MIDDLE, i] for i in everyone], max(2, math.ceil(few / n))
            for j, r in enumerate(res):
                if r.name in rep.sound:
                    r.detects, r.curve = A._smallest(
                        lambda size: float(np.mean(np.concatenate(lab.each(each, middle, size, [j])) <= ALPHAS[0])),
                        O.SIZES[shown.kind],
                    )
    rep.seconds = time.time() - t0
    return rep


def _open_yet(count, runs, level=ALPHAS[0]):
    """Which tables could still end up on either side of the line, after allowing for many, if they were shuffled more?

    The bounds are three standard errors wide, so chance in the shuffles hardly ever settles a table on the wrong side.
    """
    give = 3 * np.sqrt(count + 1)
    low, high = np.maximum(count - give, 0) / runs, np.minimum((count + give + 1) / (runs + 1), 1.0)
    return (allowing_for_many(low) <= level) & (allowing_for_many(high) > level)


def _fair_for_each(lab, ready, labels, scenes, t0, seconds):
    """Fair p-values. Tables that are not settled get more shuffles, because allowing for many tables needs them."""
    n, reported = len(ready), np.array([[p for p, _ in r.reported] for r in ready])

    def striking(p, i, use):
        return np.sum(~(p > reported[i, use] * (1 + 1e-9) + 1e-15), axis=0)

    everything = list(range(len(labels)))
    count = np.array([striking(p, i, everything) for i, p in enumerate(lab.each(STAGES[0], scenes))], float)
    runs = np.full(reported.shape, float(STAGES[0]))
    for j in everything:
        done, known = STAGES[0], ~np.isnan(reported[:, j])
        most = max(STAGES[1], 100 * n - 1)  # for one table to be left among n takes a p-value below 0.05 / n
        for stage in (min(s, most) for s in STAGES[1:]):
            now = np.where(known, (count[:, j] + 1) / (runs[:, j] + 1), np.nan)
            left = max(1, np.sum(allowing_for_many(now) <= ALPHAS[0]))
            # The line is at about 0.05 * left / n. Ten shuffled copies beyond it are enough to place a table.
            enough = done + 1 >= 10 * n / (ALPHAS[0] * left)
            still = _open_yet(np.where(known, count[:, j], np.nan), runs[:, j])
            todo = np.flatnonzero(known & (runs[:, j] == done) & still)
            late = time.time() - t0 > (2 if done >= 20 * n else 10) * seconds
            if stage <= done or enough or late or not len(todo):
                break
            for i, p in zip(todo, lab.each(stage - done, [scenes[i] for i in todo], use=[j], first=done)):
                count[i, j] += striking(p, i, [j])[0]
                runs[i, j] = stage
            done = stage
    fair = np.where(np.isnan(reported), np.nan, (count + 1) / (runs + 1))
    after = np.stack([allowing_for_many(f) for f in fair.T], axis=1)
    out = []
    for i, r in enumerate(ready):
        s = r.scramble
        out.append(OneTable(r.name, s.n, s.n_blocks, s.log10_count(),
                            *(dict(zip(labels, v[i].tolist())) for v in (reported, fair, after))))
    return out, int(runs.max())


def _find_odd(rep, ready, lab, scenes, amount, rng):
    """An analysis can be sound on average and still go wrong in a few tables whose blocks differ far more than elsewhere."""
    n = len(ready)
    odd = [i for i, r in enumerate(ready) if r.shake and n > 2 and r.shake.rarity(amount * r.shake.unit, rng) < 0.05 / n]
    if not odd or not rep.sound:
        return
    p = np.concatenate(lab.each(max(100, rep.runs), [scenes[i] for i in odd]))
    for j, r in enumerate(rep.results):
        if r.name in rep.sound:
            t = A._tally(p[:, j])
            if t.fail_evidence() >= A.SURE and t.rate() > 1.5 * LIMITS[0]:
                rep.odd[r.name] = [ready[i].name for i in odd], t.rate()
