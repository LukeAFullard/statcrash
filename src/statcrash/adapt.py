"""Getting a p-value out of whatever a function returns, and working out what the function tests."""
from __future__ import annotations

import re

import numpy as np

from .designs import DESIGNS

P_NAMES = ("pvalue", "p_value", "p", "pval", "p_val", "p-val", "p-value", "p_unc", "p-unc", "PR(>F)")


class NoPValue(TypeError):
    """The function's result holds nothing recognisable as a p-value."""


#: Parts of a fitted model that are not effects.
NOT_EFFECTS = re.compile(r"\s*(intercept|\(intercept\)|const(ant)?|residuals?|error|total|.* (var|cov|re)|sigma2?|alpha|scale)\s*$", re.I)


def _numbers(v):
    try:
        return np.asarray(v, dtype=float).ravel()
    except (TypeError, ValueError):
        return np.empty(0)


def _mentions(label, about):
    """Does a term such as ``C(method)[T.new]`` involve one of the columns ``about``? Names of levels do not count."""
    term = re.sub(r"\[[^\]]*\]", "", str(label))
    return any(re.search(rf"(?<![\w.]){re.escape(str(c))}(?!\w)", term) for c in about)


def _together(res, about):
    """One p-value for all coefficients of a column with three or more groups, if the model can give it."""
    try:
        t = res.wald_test_terms(scalar=True).table
        hit = [float(v) for k, v in zip(t.index, np.asarray(t["pvalue"], float)) if _mentions(k, about)]
    except Exception:
        return None
    return hit[0] if len(hit) == 1 else None


def _choose(p, labels, about, res=None):
    """The one p-value in ``p`` that answers the question, or NoPValue: a wrong guess would go unnoticed."""
    p = _numbers(p)
    labels = [str(k) for k in labels] if labels is not None and len(labels) == len(p) else None
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return float("nan")
    if labels is None:
        if ok.sum() == 1:
            return float(p[ok][0])
        raise NoPValue(f"the result holds {ok.sum()} p-values; return the one you mean")
    found = [(k, float(v)) for k, v in zip(labels, p) if np.isfinite(v)]
    mine = [f for f in found if about and _mentions(f[0], about)]
    if len(mine) > 1:
        joint = _together(res, about) if not any(":" in k for k, _ in mine) else None
        if joint is not None:
            return joint
    elif not mine:
        mine = [f for f in found if not NOT_EFFECTS.match(f[0])] if len(found) > 1 else found
    if len(mine) == 1:
        return mine[0][1]
    some = list(dict.fromkeys(k for k, _ in mine or found))
    raise NoPValue(f"the result holds several p-values (for {', '.join(some[:5])}{', ...' if len(some) > 5 else ''}); "
                   "return the one you mean, for example result.pvalues[name] or table.loc[name, column]")


def _labels(table):
    """What the rows of a table of results are called."""
    names = list(table.index)
    if not all(isinstance(k, (int, np.integer)) for k in names):
        return names
    text = [c for c in table.columns if len(table) and all(isinstance(v, str) for v in table[c])]
    return list(table[text[0]]) if text else None


def extract_p(res, named=False, about=()):
    """Find the p-value in a float, result object, fitted model, table, dict, or (statistic, p) tuple.

    ``named=True`` refuses bare numbers, which is how ``scan`` tells tests from descriptive statistics.
    ``about`` names the columns whose effect is in question. It picks the right row out of a regression or an ANOVA table.
    When several p-values could be meant, NoPValue is raised, because a wrong guess would go unnoticed.
    """
    bare = isinstance(res, (float, int, np.floating, np.integer)) and not isinstance(res, bool)
    if bare or (isinstance(res, np.ndarray) and res.ndim == 0):
        if named:
            raise NoPValue("a bare number, with nothing to say that it is a p-value")
        return float(res)
    summary = getattr(res, "summary", None)
    for table in (res, summary):
        if hasattr(table, "columns") and hasattr(table, "index"):
            for name in P_NAMES:
                if name in table.columns and len(_numbers(table[name])):
                    return _choose(table[name], _labels(table), about, res)
    if not hasattr(res, "columns"):
        for name in P_NAMES:
            v = res.get(name) if isinstance(res, dict) else getattr(res, name, None)
            if v is not None and not callable(v) and len(_numbers(v)):
                return _choose(v, getattr(v, "index", None) if hasattr(v, "iloc") else None, about, res)
        v = getattr(res, "pvalues", None)
        if v is not None and not callable(v) and np.ndim(v) == 1:
            labels = v.index if hasattr(v, "iloc") else getattr(getattr(res, "model", None), "exog_names", None)
            return _choose(v, labels, about, res)
    # A named tuple without a p-value name (slope, intercept, ...) must not have its second field guessed.
    if isinstance(res, tuple) and len(res) >= 2 and not hasattr(res, "_fields"):
        v = res[1]
        if isinstance(v, (float, np.floating)) or (isinstance(v, np.ndarray) and v.ndim == 0):
            return float(v)
    raise NoPValue(f"no p-value found in a result of type {type(res).__name__}; return the p-value itself, or pass get=")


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
