"""The public entry points."""
from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import designs as D
from .adapt import extract_p, get_design, infer_design
from .engine import (ALPHAS, LIMITS, Runner, Tally, clopper_pearson, evidence_above, quiet, safe_p)
from .hunt import hunt, mixture, profile, shrink
from .relations import check_relations
from .witness import find_witness, permutation_p

IDEAL = ("normal", "continuous")
#: Chance that a run wrongly accuses a method whose false-alarm rate is within the limits.
DELTA = 1e-3
MAX_CAUSES = 3


@dataclass
class Measured:
    scenario: dict
    tally: Tally
    alpha_index: int = 0

    @property
    def rate(self):
        return self.tally.rate(self.alpha_index)

    @property
    def alpha(self):
        return ALPHAS[self.alpha_index]

    @property
    def interval(self):
        return clopper_pearson(self.tally.hits[self.alpha_index], self.tally.n, 0.99)


@dataclass
class Overall:
    """The false-alarm rate averaged over all the kinds of data the hunt could choose from."""

    rates: tuple                  # at each of ALPHAS
    interval: tuple               # 99%, for the 5% level
    scenarios: int

    @property
    def widespread(self):
        return any(r > lim for r, lim in zip(self.rates, LIMITS))


@dataclass
class Finding:
    """A confirmed excess of false alarms. ``simplest`` is the plainest data that shows it."""

    level: str                    # "ideal" (bell-shaped, unrounded data) or "everyday"
    simplest: Measured
    worst: Measured
    where: dict = field(default_factory=dict)
    witness: dict | None = None


@dataclass
class Report:
    name: str
    design: D.Design
    inferred: bool
    findings: list = field(default_factory=list)
    broken: list = field(default_factory=list)
    properties: dict = field(default_factory=dict)
    stochastic: bool = False
    baseline: Measured | None = None
    overall: Overall | None = None        # how widespread any problem is
    power: dict = field(default_factory=dict)
    no_answer: dict = field(default_factory=dict)   # share of data sets with that effect that gave NaN or an error
    failures: tuple | None = None         # (scenario, share, error)
    unconfirmed: int = 0
    cautious: Measured | None = None
    sims: int = 0
    seconds: float = 0.0
    interval: bool = False
    clean_scenarios: int = 0
    cut_short: bool = False               # ran out of time; the hunt covered less than planned

    @property
    def blind(self):
        """Misses even an enormous effect of every kind the design knows about."""
        return bool(self.power) and max(self.power.values()) < 0.2

    @property
    def serious_broken(self):
        return [b for b in self.broken if b.serious]

    @property
    def overcautious(self):
        """Uses less than half of the false-alarm rate it is allowed, on data of ordinary size.

        That is safe but wasteful: real effects are missed. It does not make ``ok`` false, and some
        methods (Kolmogorov-Smirnov with ties, for example) are known to behave this way.
        """
        return self.cautious is not None and not self.blind

    @property
    def ok(self):
        return not (self.findings or self.serious_broken or self.blind)

    def text(self):
        from .report import to_text
        return to_text(self)

    __str__ = __repr__ = text  # notebooks and R show the report too

    def to_dict(self):
        from .report import to_dict
        return to_dict(self)


def _as_call(func, get, interval, truth, scenario_box=None):
    if not interval:
        return lambda *a: (get or extract_p)(func(*a))
    pick = get or (lambda r: (r[0], r[1]))

    def call(*a):
        lo, hi = pick(func(*a))
        lo, hi = float(lo), float(hi)
        if math.isnan(lo) or math.isnan(hi):
            return math.nan
        t = truth(scenario_box[0]) if callable(truth) else truth
        # A 95% interval that misses the truth is a false alarm at the 5% level, and says nothing at 1%.
        return 1.0 if lo <= t <= hi else 0.03
    return call


def _measure(tally):
    """Report at the familiar 5% level when that level shows the problem, otherwise at 1%."""
    return 0 if evidence_above(tally.hits[0], tally.n, LIMITS[0]) > math.log(100) else int(
        np.argmax([k / tally.n / lim for k, lim in zip(tally.hits, LIMITS)]))


def crash_test(func, design=None, *, get=None, assumes=(), handles=(), min_n=8, max_n=200,
               sims=None, seconds=60.0, seed=0, workers=None, name=None, interval=False, truth=0.0,
               varies_with=(), witness=True, where=True):
    """Hunt for realistic data in which ``func`` misleads.

    Parameters
    ----------
    func : callable returning a p-value, or anything a p-value can be found in.
    design : one of ``statcrash.DESIGNS`` or a ``Design``. Worked out from behaviour when omitted.
    get : optional function that pulls the p-value (or the interval) out of the result.
    assumes : what the method openly requires: ``"normal"`` and/or ``"continuous"``. The hunt then
        stays inside those limits.
    handles : what the method claims to cope with: ``"memory"``, ``"season"``.
    varies_with : changes that rightly alter the answer: ``"units"``, ``"offset"``, ``"order"``.
    min_n, max_n : range of sample sizes (per group) to consider.
    sims : total simulations. By default chosen so that the run takes about ``seconds``, and the hunt
        is cut short (and says so) after four times that. Give ``sims`` for a repeatable result.
    interval, truth : set ``interval=True`` for a function that returns a 95% interval; ``truth`` is
        the value it should contain, or a function of the scenario (see ``statcrash.truth``).

    Returns
    -------
    Report
    """
    t0 = time.time()
    deadline = t0 + 4 * seconds if sims is None else math.inf
    name = name or getattr(func, "__name__", None) or type(func).__name__
    box = [None]
    call = _as_call(func, get, interval, truth, box)
    inferred = design is None
    if inferred:
        if interval:
            raise ValueError("an interval needs a design, for example design='population'")
        with quiet():
            design = infer_design(call)
        if design is None:
            raise ValueError(
                f"could not work out what {name} tests. It must accept arrays and return the same "
                f"p-value for the same data. Pass design=, one of: {', '.join(D.DESIGNS)}.")
    design = get_design(design)
    if interval and callable(truth):
        inner = design.generate

        def generate(rng, sc):
            box[0] = sc
            return inner(rng, sc)
        design = D.Design(design.name, design.null, design.axes, generate, None, {}, design.order_matters,
                          design.size_axes)

    rng = np.random.default_rng([seed, 1])
    levels = [("ideal", tuple(set(IDEAL) | set(assumes))), ("everyday", tuple(assumes))]
    if not any(a.tag in IDEAL for a in design.axes.values()):
        levels = levels[1:]                     # a table of counts, say, is never bell-shaped
    elif set(IDEAL) <= set(assumes):
        levels = levels[:1]
    rep = Report(name, design, inferred, interval=interval)

    with Runner(call, design, seed, workers) as run:
        ax_all = design.active_axes(assumes, handles, min_n, max_n)
        base = design.plain(ax_all)
        if sims is None:
            with quiet():                       # some methods are far slower on large samples
                t1, tried = time.perf_counter(), 0
                for q in (1 / 3, 2 / 3, 0.99):
                    sizes = {k: ax_all[k].levels[int(len(ax_all[k].levels) * q)] for k in design.size_axes}
                    sc = {**base, **sizes}
                    for _ in range(2):
                        safe_p(call, design.generate(rng, sc))
                        tried += 1
                cost = (time.perf_counter() - t1) / tried
            n_work = run.pool._processes if run.pool else 1
            sims = int(np.clip(0.6 * seconds * n_work / max(cost + 6e-5, 1e-6), 6000, 60000))
        confirm_n = int(np.clip(sims // 10, 1000, 5000))
        need = math.log(2 * MAX_CAUSES * len(levels) / DELTA)

        rep.baseline = Measured(base, run.many([base], confirm_n)[0])
        for eff in design.effects:
            sc = {**base, **{k: min(ax_all[k].levels, key=lambda v: abs(v - 50))
                             for k in design.size_axes}}
            t = run.many([sc], 200, kind=eff)[0]
            rep.power[eff], rep.no_answer[eff] = t.rate(), t.failed / t.n

        known, worst_fail = [], None
        for li, (level, ass) in enumerate(levels):
            axes = design.active_axes(ass, handles, min_n, max_n)
            share = (0.3 if li == 0 else 0.7) if len(levels) == 2 else 1.0
            budget = 0.5 * sims * share
            for round_ in range(MAX_CAUSES):
                if time.time() > deadline:
                    rep.cut_short = True
                    break
                ranked = hunt(run, axes, design.plain(axes), budget / (1 if round_ == 0 else 3), rng,
                              known=known, deadline=deadline)
                rep.clean_scenarios += len(ranked)
                for sc, t in ranked:
                    if t.n and t.failed / t.n >= 0.02:
                        plainness = sum(sc[k] != a.plain for k, a in axes.items())
                        cand = (plainness, -t.failed / t.n, sc, t)
                        if worst_fail is None or cand[:2] < worst_fail[:2]:
                            worst_fail = cand
                hit = None
                for sc, t in ranked[:5]:
                    if t.score() < 1:
                        break
                    bad, tally = run.decide(sc, 2000, need=math.log(50))
                    if bad:
                        hit = sc
                        break
                if hit is None:
                    break
                simple = shrink(run, axes, hit, tally)
                known.append(simple)
                # Fresh data, sampled until the evidence is overwhelming or clearly absent. The evidence is
                # valid at any stopping point; the reported rate then comes from a separate fixed sample.
                sure = [sc for sc in (simple, hit) if run.decide(sc, 12000, need=need, start=500)[0]]
                if not sure:
                    rep.unconfirmed += 1
                    continue
                tallies = run.many([sure[0], sure[-1]], confirm_n)
                f = Finding(level, *(Measured(sc, t, _measure(t))
                                     for sc, t in zip((sure[0], sure[-1]), tallies)))
                if where:
                    f.where = profile(run, axes, f.simplest.scenario, 400)
                rep.findings.append(f)
        if worst_fail:
            _, _, sc, t = worst_fail
            rep.failures = (sc, t.failed / t.n, t.error)
        rep.overall = _overall(run, mixture(np.random.default_rng([seed, 2]), ax_all, base, confirm_n // 20), 20)
        rep.cautious = _cautious(run, design, ax_all, base)
        rep.sims = run.used

    if witness and not interval:
        for f in rep.findings:
            for m in (f.simplest, f.worst):
                f.witness = f.witness or find_witness(call, design, m.scenario, rng)
    if not interval:
        some = [base] + [{**base, k: a.levels[-1 if a.levels[-1] != a.plain else 0]}
                         for k, a in ax_all.items() if k not in design.size_axes]
        rep.broken, rep.properties, rep.stochastic = check_relations(call, design, some, rng,
                                                                           varies_with=varies_with)
    rep.seconds = time.time() - t0
    return rep


def _overall(run, scenarios, m):
    """Mean false-alarm rate over random scenarios, with an interval that allows for how much they differ."""
    r = np.array([[t.rate(i) for i in range(len(ALPHAS))] for t in run.many(scenarios, m)])
    mean, half = r.mean(axis=0), 2.576 * r[:, 0].std(ddof=1) / math.sqrt(len(r))
    return Overall(tuple(map(float, mean)), (max(0.0, float(mean[0] - half)), min(1.0, float(mean[0] + half))), len(r))


def _cautious(run, design, axes, base):
    """First scenario (plain, then one unusual feature at a time) where the test wastes its allowance."""
    big = {**base, **{k: min(axes[k].levels, key=lambda v: abs(v - 50)) for k in design.size_axes}}
    for sc in [base] + [{**big, k: a.levels[-1]} for k, a in axes.items()
                        if a.ordered and k not in design.size_axes and a.levels[-1] != a.plain]:
        t = run.wasteful(sc)
        if t:
            return Measured(sc, t, 0)
    return None


def assert_calibrated(func, design=None, **kw):
    """For a test suite: raises AssertionError with the full report if ``func`` misleads.

    A method whose false-alarm rate is within the limits fails this by bad luck less than once in a
    thousand runs, so it does not make a test suite flaky.
    """
    kw.setdefault("seconds", 20)
    rep = crash_test(func, design, **kw)
    if not rep.ok:
        raise AssertionError("\n" + rep.text())
    return rep


def repair(func, design=None, *, get=None, B=999, seed=0):
    """Turn a miscalibrated test into an exact one, without touching its code.

    Returns a function that gives a permutation p-value using ``func``'s own p-value as the measure of
    surprise. Exact when the design's re-arrangements are fair under the null hypothesis: not for data
    with memory or a season, and for ``two-sample`` only when "no difference" means the same
    population.
    """
    call = _as_call(func, get, False, None)
    if design is None:
        with quiet():
            design = infer_design(call)
        if design is None:
            raise ValueError("could not work out the design; pass design=")
    design = get_design(design)
    if design.permute is None:
        raise ValueError(f"no exact repair exists for the {design.name} design")

    @functools.wraps(func)
    def exact(*args):
        args = tuple(np.asarray(a) if design.name == "table" else np.asarray(a, dtype=float) for a in args)
        with quiet():
            return permutation_p(call, args, design.permute, np.random.default_rng(seed), B)
    return exact


def scan(module, *, include=None, skip=(), progress=None, **kw):
    """Crash-test every function in a module that takes data and gives a p-value.

    Returns ``{name: Report}``. Functions whose purpose cannot be worked out are left out. The purpose is
    a guess from behaviour, so read each report's "null" line: a test of some other null hypothesis (a
    unit-root test, say) rejects "nothing changes over time" for good reason.
    """
    kw.setdefault("seconds", 15)
    out = {}
    for n in sorted(dir(module)):
        f = getattr(module, n)
        if (n.startswith("_") or isinstance(f, type) or not callable(f) or n in skip
                or (include and n not in include)):
            continue
        get = functools.partial(extract_p, named=True)
        with quiet():
            try:
                design = infer_design(_as_call(f, get, False, None))
            except Exception:
                design = None
        if design is None:
            continue
        try:
            r = crash_test(f, design, name=n, get=get, **kw)
            if r.blind:                             # more likely that the guess was wrong
                raise ValueError("responds to no effect tried, so its purpose is unclear")
            r.inferred = True
            out[n] = r
        except Exception as e:                      # one odd function must not end the scan
            if progress:
                progress(n, e)
            continue
        if progress:
            progress(n, out[n])
    return out
