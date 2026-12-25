"""One small data set that shows the problem, and a general repair."""
from __future__ import annotations

import math

import numpy as np

from .designs import DESIGNS
from .engine import quiet, safe_p


def permutation_p(call, args, permute, rng, B=999, p0=None):
    """Exact p-value for one data set, using the function's own p-value as the test statistic.

    If the null is true, the data and their re-arrangements are equally likely, so the rank of the
    reported p-value among the p-values of the re-arrangements is itself a valid p-value, whatever
    the function does internally. Failures count as "at least as extreme", which is the safe side.
    """
    p0 = safe_p(call, args)[0] if p0 is None else p0
    if not math.isfinite(p0):
        return math.nan
    count = 0
    for _ in range(B):
        q = safe_p(call, permute(rng, args))[0]
        count += (not math.isfinite(q)) or q <= p0 * (1 + 1e-9) + 1e-15
    return (count + 1) / (B + 1)


def _drop(design, args, idx):
    """Remove observations by position; None when the design does not allow it.

    Only the built-in designs are cut: a custom one may need whole years, say.
    """
    if design.name == "table" or DESIGNS.get(design.name) is not design:
        return None
    if design.name in ("two-sample", "k-sample"):
        sizes = np.cumsum([0] + [len(a) for a in args])
        keep = np.ones(sizes[-1], bool)
        keep[idx] = False
        return tuple(a[keep[s:e]] for a, s, e in zip(args, sizes, sizes[1:]))
    return tuple(np.delete(a, idx) for a in args)


def find_witness(call, design, scenario, rng, tries=400, min_n=5, B=999):
    """Search the failing scenario for a data set whose reported p-value is plainly wrong.

    "Plainly wrong" means reported p <= 0.01 while the exact permutation p-value is above 0.10. The
    data set is then cut down for as long as that remains true.
    """
    if design.permute is None:
        return None

    def wrong(args, p, B):
        if not (p <= 0.01):
            return None
        q = permutation_p(call, args, design.permute, rng, B, p0=p)
        return q if q > 0.10 else None

    best = None
    with quiet():
        checked = 0
        for _ in range(tries):
            args = design.generate(rng, scenario)
            p, _ = safe_p(call, args)
            if not (p <= 0.01):
                continue
            checked += 1
            q = wrong(args, p, 199)
            if q and (best is None or q / max(p, 1e-300) > best[2] / max(best[1], 1e-300)):
                best = (args, p, q)
            if checked >= 25:
                break
        if best is None:
            return None
        args = best[0]
        total = sum(len(a) for a in args) if design.name in ("two-sample", "k-sample") else len(args[0])
        block = max(1, total // 4)
        while block >= 1:
            i = 0
            while True:
                total = (sum(len(a) for a in args) if design.name in ("two-sample", "k-sample")
                         else len(args[0]))
                if i >= total:
                    break
                trial = _drop(design, args, np.arange(i, min(i + block, total)))
                if trial is not None and min(len(a) for a in trial) >= min_n:
                    p, _ = safe_p(call, trial)
                    if wrong(trial, p, 99):
                        args = trial
                        continue
                i += block
            block //= 2
        p, _ = safe_p(call, args)
        q = permutation_p(call, args, design.permute, rng, B, p0=p)
    if not (p <= 0.01 and q > 0.10):       # shrinking went too far for the exact check: keep the original
        args, p = best[0], best[1]
        with quiet():
            q = permutation_p(call, args, design.permute, rng, B, p0=p)
        if q <= 0.05:
            return None
    return {"data": tuple(np.asarray(a) for a in args), "reported": p, "exact": q}
