"""Hunting for a scenario where the method misleads, then boiling it down to its cause."""
from __future__ import annotations

import math
import time

import numpy as np

from .engine import LIMITS, Tally


def _key(sc):
    return tuple(sorted(sc.items(), key=lambda kv: kv[0]))


def _random(rng, axes, base):
    """A random scenario; each non-size axis stays plain half the time, so causes can be separated."""
    sc = dict(base)
    for k, a in axes.items():
        if k.startswith("n") or rng.random() < 0.5:
            sc[k] = a.levels[rng.integers(len(a.levels))]
    return sc


def mixture(rng, axes, base, count):
    """Random scenarios standing for "whatever data come along", drawn without regard to how the method does."""
    return [_random(rng, axes, base) for _ in range(count)]


def _mutate(rng, axes, sc):
    out = dict(sc)
    for k in rng.choice(list(axes), size=min(len(axes), int(rng.integers(1, 3))), replace=False):
        lv = axes[k].levels
        i = lv.index(out[k])
        if axes[k].ordered and rng.random() < 0.6:
            i = int(np.clip(i + rng.choice([-1, 1]), 0, len(lv) - 1))
        else:
            i = int(rng.integers(len(lv)))
        out[k] = lv[i]
    return out


def _group(name, axis):
    return axis.tag or name


def covers(axes, cause, sc):
    """Is ``sc`` another case of ``cause``?

    Unusual features are compared by kind, so rounding and values below detection both count as ties.
    When sample size alone was the cause, sizes at least as extreme are covered, in either group.
    """
    size = {k for k in axes if k in ("n", "n1", "n2")}
    kinds = {_group(k, a) for k, a in axes.items() if k not in size and cause[k] != a.plain}
    if kinds:
        return kinds <= {_group(k, a) for k, a in axes.items() if k not in size and sc[k] != a.plain}

    def beyond(pick):
        for k in size:
            plain, c, v = axes[k].plain, cause[k], sc[pick.get(k, k)]
            if (c < plain and v > c) or (c > plain and v < c):
                return False
        return True
    return beyond({}) or ({"n1", "n2"} <= size and beyond({"n1": "n2", "n2": "n1"}))


def hunt(runner, axes, base, budget, rng, first=100, known=(), deadline=math.inf):
    """Evolutionary search. Returns [(scenario, tally)], worst first.

    Starts from the plain scenario, each axis at its extremes and random mixtures; then repeatedly
    spends simulations on the worst-looking scenarios and on neighbours of them.
    """
    seen = {}

    def allowed(sc):
        return _key(sc) not in seen and not any(covers(axes, k, sc) for k in known)

    def try_out(scs):
        fresh = []
        for sc in scs:
            if allowed(sc):
                seen[_key(sc)] = (sc, Tally())
                fresh.append(sc)
        for sc, t in zip(fresh, runner.many(fresh, first) if fresh else []):
            seen[_key(sc)][1].add(t)

    start, used0 = [dict(base)], runner.used
    for k, a in axes.items():
        for v in {a.levels[0], a.levels[-1]} if a.ordered else a.levels:
            start.append({**base, k: v})
    for _ in range(12 * max(4, len(axes))):
        start.append(_random(rng, axes, base))
    try_out(start[: max(8, int(0.5 * budget / first))])

    stale = 0
    while runner.used - used0 < budget and stale < 3 and time.time() < deadline:
        before = runner.used
        ranked = sorted(seen.values(), key=lambda st: -st[1].score())
        top = [st for st in ranked[:10] if st[1].n < 10 * first]
        if top:
            for (sc, t), extra in zip(top, runner.many([s for s, _ in top], 2 * first)):
                t.add(extra)
        ranked = sorted(seen.values(), key=lambda st: -st[1].score())
        if not ranked:
            break
        try_out([_mutate(rng, axes, ranked[i % min(8, len(ranked))][0]) for i in range(16)]
                + [_random(rng, axes, base) for _ in range(4)])
        stale = stale + 1 if runner.used == before else 0
    return sorted(seen.values(), key=lambda st: -st[1].score())


def shrink(runner, axes, scenario, tally, m=400, keep=0.3):
    """Make the scenario as plain as it can be while the method still clearly fails in it.

    A plainer scenario is accepted when it keeps at least ``keep`` of the excess false alarms, so a
    gross failure is not boiled down to some other, marginal one.
    """
    excess = [k / tally.n - lim for k, lim in zip(tally.hits, LIMITS)]
    i = int(np.argmax([e / lim for e, lim in zip(excess, LIMITS)]))
    bar = LIMITS[i] + keep * excess[i]

    def still_fails(trial):
        t = runner.many([trial], m)[0]
        if t.rate(i) < bar:
            return False
        while t.fail_evidence() < math.log(20) and t.n < 4 * m:
            t.add(runner.many([trial], m)[0])
            if t.rate(i) < bar:
                return False
        return t.fail_evidence() >= math.log(20)

    sc, changed = dict(scenario), True
    while changed:
        changed = False
        # Unusual features first, sample sizes last: "fails with ties at n=30" beats "fails at n=8".
        for k in sorted(axes, key=lambda k: k in ("n", "n1", "n2")):
            for v in axes[k].toward_plain(sc[k]):
                trial = {**sc, k: v}
                if still_fails(trial):
                    sc, changed = trial, True
                    break
    return sc


def profile(runner, axes, scenario, m=400):
    """How the false-alarm rate changes along each axis that matters."""
    out = {}
    for k, a in axes.items():
        if scenario[k] == a.plain and k not in ("n", "n1", "n2"):
            continue
        out[k] = list(zip(a.levels, runner.many([{**scenario, k: v} for v in a.levels], m)))
    return out
