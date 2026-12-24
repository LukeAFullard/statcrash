"""Answers that should not change when nothing real has changed.

Some changes should never matter to a p-value: the order in which observations are listed, the units of
measurement, or a constant added to every value of a comparison. These are always checked (``ALWAYS``);
a method that truly depends on one can say so with ``varies_with=``.

Others matter to some methods and not to others: a one-sided test cares which group comes first. Here
the function itself shows which it is. If its answer survives the change on essentially every data set,
the property belongs to the method, and the rare data sets that break it are reported. If the answer
usually changes, the method does not have the property and nothing is said.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from .engine import quiet


ALWAYS = ("order", "units", "offset")


@dataclass
class Broken:
    family: str
    change: str
    before: float
    after: float
    share: float          # share of data sets on which the change altered the answer
    data: tuple
    error: str = ""
    always: bool = False

    @property
    def serious(self):
        """Would someone reading the p-value be told something different?"""
        if self.error or self.family == "input":
            return True
        a, b = self.before, self.after
        return any((a <= c) != (b <= c) for c in (0.05, 0.01)) and abs(a - b) > 1e-3 or abs(a - b) > 0.05


def _all(f):
    return lambda rng, args: tuple(f(a) for a in args)


def _series(args):
    import pandas as pd
    return tuple(pd.Series(a, index=np.arange(len(a))[::-1] * 3 + 100) for a in args)


def families(design):
    """name -> [(label, transform, mild?)]"""
    out = {}
    if design.name == "table":
        out["order"] = [("groups listed in the other order", lambda r, a: (a[0][::-1].copy(),), True)]
        return out
    if design.name in ("two-sample", "k-sample"):
        out["order"] = [("observations listed in another order",
                         lambda r, a: tuple(r.permutation(x) for x in a), True)]
        out["swap"] = [("groups given in the other order", lambda r, a: tuple(a[::-1]), True)]
    elif design.name in ("paired", "association"):
        def shuffle(r, a):
            i = r.permutation(len(a[0]))
            return tuple(x[i] for x in a)
        out["order"] = [("pairs listed in another order", shuffle, True)]
        out["swap"] = [("x and y exchanged", lambda r, a: tuple(a[::-1]), True)]
    elif not design.order_matters:
        out["order"] = [("observations listed in another order",
                         lambda r, a: (r.permutation(a[0]),), True)]
    elif design.name == "series":
        out["reverse"] = [("time reversed", lambda r, a: (a[0][::-1].copy(),), True)]
    out["units"] = [("values doubled", _all(lambda x: x * 2), True)] + [
        (f"values multiplied by {k} (a change of units)", _all(lambda x, k=k: x * float(k)), False)
        for k in ("1000", "1e6", "0.001", "1e-6", "1e-9")]
    if design.name not in ("centre",):
        out["offset"] = [("4 added to every value", _all(lambda x: x + 4), True)] + [
            (f"{k} added to every value", _all(lambda x, k=k: x + float(k)), False)
            for k in ("1000", "-1000")]
    out["mirror"] = [("every value multiplied by -1", _all(lambda x: -x), True)]
    out["container"] = [
        ("plain Python lists instead of arrays", _all(lambda x: x.tolist()), False),
        ("pandas Series with their own index", lambda r, a: _series(a), False),
        ("the same numbers as 32-bit floats", _all(lambda x: x.astype(np.float32)), False)]
    return out


def _p(call, args):
    try:
        v = float(call(*args))
    except Exception as e:
        return math.nan, f"{type(e).__name__}: {str(e)[:90]}"
    return v, ("" if math.isfinite(v) else "returned NaN")


def check_relations(call, design, scenarios, rng, per_scenario=6, varies_with=()):
    """Returns (broken, notes, stochastic)."""
    broken, properties = [], {}
    with quiet():
        sets = []
        for sc in scenarios:
            for _ in range(per_scenario):
                args = design.generate(rng, sc)
                p, why = _p(call, copy.deepcopy(args))
                if not why:
                    sets.append((args, p))
        if not sets:
            return [], {}, False
        again = [_p(call, copy.deepcopy(a))[0] for a, _ in sets]
        if any(abs(p - q) > 1e-9 for (_, p), q in zip(sets, again)):
            return [], {}, True

        for args, p in sets[:20]:                       # does the function change the caller's data?
            mine = copy.deepcopy(args)
            _p(call, mine)
            if any(not np.array_equal(a, b, equal_nan=True) for a, b in zip(args, mine)):
                q = _p(call, mine)[0]
                broken.append(Broken("input", "the function overwrites the data it is given", p, q, 1.0, args))
                break

        for fam, changes in families(design).items():
            if fam in varies_with:
                continue
            res = []
            for label, f, mild in changes:
                bad, errs = [], []
                for args, p in sets:
                    try:
                        q, why = _p(call, f(rng, args))
                    except ImportError:
                        break
                    if why:
                        errs.append((args, p, why))
                    elif abs(q - p) > 1e-6 + 1e-3 * min(p, q):
                        bad.append((args, p, q))
                res.append((label, mild, bad, errs))
            milds = [r for r in res if r[1]]
            holds = all(len(r[2]) + len(r[3]) <= 0.05 * len(sets) for r in milds)
            properties[fam] = holds if milds else True
            if not properties[fam] and fam not in ALWAYS:
                continue
            found = []
            for label, _, bad, errs in res:
                if fam == "container" and len(errs) == len(sets):
                    continue                              # simply does not accept this container
                hits = [Broken(fam, label, p, q, len(bad) / len(sets), a) for a, p, q in bad]
                if errs and fam != "container":
                    hits += [Broken(fam, label, p, math.nan, len(errs) / len(sets), a, w)
                             for a, p, w in errs]
                if hits:
                    found.append(max(hits, key=lambda b: (b.serious, abs(b.before - b.after)
                                                           if not b.error else 0)))
            if fam == "container":
                broken += found
            elif found:                         # one report per family: the mildest change that matters
                broken.append(next((b for b in found if b.serious), found[0]))
    return broken, properties, False
