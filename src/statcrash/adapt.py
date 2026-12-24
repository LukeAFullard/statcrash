"""Getting a p-value out of whatever a function returns, and working out what the function tests."""
from __future__ import annotations

import numpy as np

from .designs import DESIGNS

P_NAMES = ("pvalue", "p_value", "p", "pval", "p_val", "p-val", "p-value", "p_unc", "p-unc", "PR(>F)")


class NoPValue(TypeError):
    """The function's result holds nothing recognisable as a p-value."""


def _scalar(v):
    try:
        a = np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    return float(a[0]) if a.size >= 1 else None


def extract_p(res, named=False):
    """Find the p-value in a float, result object, dict, pandas row, or (statistic, p) tuple.

    ``named=True`` refuses bare numbers, which is how ``scan`` tells tests from descriptive statistics.
    """
    bare = isinstance(res, (float, int, np.floating, np.integer)) and not isinstance(res, bool)
    if bare or (isinstance(res, np.ndarray) and res.ndim == 0):
        if named:
            raise NoPValue("a bare number, with nothing to say that it is a p-value")
        return float(res)
    columns = getattr(res, "columns", None)
    for name in P_NAMES:
        if columns is not None:
            if name in columns:
                v = _scalar(res[name].to_numpy())
                if v is not None:
                    return v
            continue
        if isinstance(res, dict):
            if name in res:
                v = _scalar(res[name])
                if v is not None:
                    return v
            continue
        v = getattr(res, name, None)
        if v is not None and not callable(v):
            v = _scalar(v)
            if v is not None:
                return v
    # A named tuple without a p-value name (slope, intercept, ...) must not have its second field guessed.
    if isinstance(res, tuple) and len(res) >= 2 and not hasattr(res, "_fields"):
        v = res[1]
        if isinstance(v, (float, np.floating)) or (isinstance(v, np.ndarray) and v.ndim == 0):
            return float(v)
    raise NoPValue(f"no p-value found in a result of type {type(res).__name__}; pass get=...")


def infer_design(call, rng=None):
    """Work out what kind of question ``call`` answers from how it behaves.

    ``call`` takes arrays and returns a p-value. The function is probed with small data sets:

    * changes when the pairing of x and y is broken?  -> it uses pairs, otherwise two groups;
    * uses pairs, and changes when y is shifted?      -> paired comparison, otherwise association;
    * one sample, changes when the order is shuffled? -> a series in time;
    * one sample, unchanged by a shift?               -> normality (shape), otherwise centre.

    Returns a design name, or None when the function accepts none of the inputs.
    """
    rng = np.random.default_rng(12345) if rng is None else rng

    def p(*args):
        try:
            v = float(call(*args))
        except Exception:
            return None
        return v if np.isfinite(v) and -1e-9 <= v <= 1 + 1e-9 else None

    def differs(pairs):
        """Did any probe change the answer? None if the probes could not be run."""
        seen = [abs(a - b) > 1e-6 for a, b in pairs if a is not None and b is not None]
        return any(seen) if seen else None

    def noisy(make):
        d = differs([(p(*a), p(*a)) for a in (make() for _ in range(3))])
        return bool(d)

    def two():
        a = rng.normal(size=25)
        return a, 0.5 * a + rng.normal(size=25) + 0.3

    if p(*two()) is not None:
        if noisy(two):
            return None
        probes = [two() for _ in range(6)]
        pairing = differs([(p(a, b), p(a, b[::-1].copy())) for a, b in probes])
        if not pairing:
            return "two-sample"
        return "paired" if differs([(p(a, b), p(a, b + 0.4)) for a, b in probes]) else "association"

    def one():
        return (rng.normal(size=48) + 0.25,)

    if p(*one()) is not None:
        if noisy(one):
            return None
        probes = [one()[0] for _ in range(6)]
        if differs([(p(x), p(rng.permutation(x))) for x in probes]):
            return "series"
        return "centre" if differs([(p(x), p(x + 0.3)) for x in probes]) else "normality"

    def table():
        return (np.array([[12, 18], [7, 23]]) + rng.integers(0, 4, size=(2, 2)),)

    return "table" if p(*table()) is not None else None


def get_design(design):
    if isinstance(design, str):
        try:
            return DESIGNS[design]
        except KeyError:
            raise ValueError(f"unknown design {design!r}; choose from {', '.join(DESIGNS)}") from None
    return design
