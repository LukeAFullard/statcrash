"""Null worlds: how to make realistic data in which there is nothing to find.

A *design* knows four things about one kind of statistical question:

* how to generate data for which the null hypothesis is exactly true;
* which features of the data can be varied (the *axes*) and what "plain" means for each;
* which re-arrangements leave the null hypothesis true (``permute``), which is what makes an exact
  answer available for any single data set;
* what a real effect looks like (``effects``), so that a test that can never find anything is caught.

A *scenario* is a plain dict holding one level for every axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

N_LEVELS = (4, 5, 6, 8, 10, 12, 15, 20, 30, 50, 80, 120, 200)


@dataclass(frozen=True)
class Axis:
    """One feature of the data. ``plain`` is the unremarkable level that shrinking aims for."""

    levels: tuple
    plain: object
    tag: str | None = None      # assumption that switches this axis off, e.g. "normal"
    needs: str | None = None    # only switched on when the method claims to handle this
    ordered: bool = True
    also: tuple = ()            # further assumptions that switch it off, without naming the cause

    def toward_plain(self, level):
        """Levels strictly between ``level`` and plain, nearest to plain first (plain included)."""
        i, j = self.levels.index(level), self.levels.index(self.plain)
        if not self.ordered:
            return [self.plain] if i != j else []
        step = 1 if i < j else -1
        return [self.levels[k] for k in range(j, i, -step)]


# --------------------------------------------------------------------------- noise
def noise(rng, n, shape):
    """Independent draws, centred on zero (mean, or median for skewed shapes), spread about 1."""
    if shape == "normal":
        return rng.normal(size=n)
    if shape == "flat":
        return rng.uniform(-1.732, 1.732, size=n)
    if shape == "heavy-tailed":
        return rng.standard_t(3, size=n) / 1.732
    if shape == "two-humped":
        return rng.choice([-0.95, 0.95], size=n) + 0.31 * rng.normal(size=n)
    if shape == "skewed":                      # like most concentrations
        return (np.exp(0.6 * rng.normal(size=n)) - 1.0) / 0.77
    if shape == "very skewed":                 # like E. coli or turbidity
        return (np.exp(1.2 * rng.normal(size=n)) - 1.0) / 4.0
    raise ValueError(f"unknown shape {shape!r}")


SHAPES = ("normal", "flat", "heavy-tailed", "two-humped", "skewed", "very skewed")
SYMMETRIC = ("normal", "flat", "heavy-tailed", "two-humped")


def record(x, rounding, floor):
    """Write numbers down the way people do: rounded, and with the lowest ones all equal.

    Both steps treat every value alike, so they cannot create a difference between groups.
    """
    if floor:
        cut = np.quantile(x, floor)
        x = np.where(x < cut, cut, x)
    if rounding:
        x = np.round(x / rounding) * rounding + 0.0
    return x


def _data_axes(shapes=SHAPES, floor=True):
    axes = {
        "shape": Axis(shapes, "normal", tag="normal", ordered=False),
        "rounding": Axis((0, 0.125, 0.25, 0.5, 1.0), 0, tag="continuous"),
    }
    if floor:
        # Values piled up at a detection limit are neither continuous nor bell-shaped.
        axes["floor"] = Axis((0, 0.1, 0.3, 0.5, 0.7), 0, tag="continuous", also=("normal",))
    return axes


def _split(x, sizes):
    return tuple(np.split(x, np.cumsum(sizes)[:-1]))


@dataclass(frozen=True)
class Design:
    name: str
    null: str
    axes: dict
    generate: Callable            # (rng, scenario) -> tuple of arrays
    permute: Callable | None      # (rng, args) -> tuple of arrays
    effects: dict = field(default_factory=dict)   # name -> (rng, scenario) -> args
    order_matters: bool = False
    size_axes: tuple = ("n",)

    def active_axes(self, assumes=(), handles=(), min_n=8, max_n=200):
        out = {}
        for name, ax in self.axes.items():
            if ax.tag in assumes or set(ax.also) & set(assumes) or (ax.needs and ax.needs not in handles):
                continue
            if name in self.size_axes:
                lv = tuple(v for v in ax.levels if min_n <= v <= max_n)
                if not lv:
                    raise ValueError(f"no sample sizes between {min_n} and {max_n}")
                plain = min(lv, key=lambda v: abs(v - ax.plain))
                ax = Axis(lv, plain)
            out[name] = ax
        return out

    def plain(self, axes):
        sc = {k: a.plain for k, a in self.axes.items()}
        sc.update({k: a.plain for k, a in axes.items()})
        return sc


# --------------------------------------------------------------------------- two samples
def _g_two(rng, s):
    x = record(noise(rng, s["n1"] + s["n2"], s["shape"]), s["rounding"], s["floor"])
    return x[: s["n1"]], x[s["n1"]:]


def _p_groups(rng, args):
    return _split(rng.permutation(np.concatenate(args)), [len(a) for a in args])


def _e_two_shift(rng, s):
    a, b = _g_two(rng, s)
    return a, b + 4.0


def _e_two_spread(rng, s):
    a, b = _g_two(rng, s)
    return a, b * 10.0


TWO = Design(
    "two-sample", "both groups come from the same population",
    {"n1": Axis(N_LEVELS, 30), "n2": Axis(N_LEVELS, 30), **_data_axes()},
    _g_two, _p_groups, {"shift": _e_two_shift, "spread": _e_two_spread}, size_axes=("n1", "n2"))


# --------------------------------------------------------------------------- k samples
def _k_sizes(s):
    k, big = s["groups"], int(round(s["n"] * s["imbalance"]))
    return [big] + [s["n"]] * (k - 1)


def _g_k(rng, s):
    sizes = _k_sizes(s)
    return _split(record(noise(rng, sum(sizes), s["shape"]), s["rounding"], s["floor"]), sizes)


def _e_k(kind):
    def f(rng, s):
        g = _g_k(rng, s)
        return tuple(x + 3.0 * i if kind == "shift" else x * 6.0 ** i for i, x in enumerate(g))
    return f


K = Design(
    "k-sample", "all groups come from the same population",
    {"groups": Axis((3, 4, 6, 10), 3), "n": Axis(N_LEVELS, 30), "imbalance": Axis((1, 2, 5), 1),
     **_data_axes()},
    _g_k, _p_groups, {"shift": _e_k("shift"), "spread": _e_k("spread")})


# --------------------------------------------------------------------------- paired
def _g_paired(rng, s):
    n, r = s["n"], s["pairing"]
    shared = noise(rng, n, s["shape"])
    a, b = (np.sqrt(r) * shared + np.sqrt(1 - r) * noise(rng, n, s["shape"]) for _ in range(2))
    x = record(np.concatenate([a, b]), s["rounding"], s["floor"])
    return x[:n], x[n:]


def _p_paired(rng, args):
    a, b = args
    flip = rng.random(len(a)) < 0.5
    return np.where(flip, b, a), np.where(flip, a, b)


def _e_paired(rng, s):
    a, b = _g_paired(rng, s)
    return a, b + 4.0


PAIRED = Design(
    "paired", "within each pair, either value was equally likely to be the first",
    {"n": Axis(N_LEVELS, 30), "pairing": Axis((0, 0.5, 0.9), 0.5), **_data_axes()},
    _g_paired, _p_paired, {"shift": _e_paired})


# --------------------------------------------------------------------------- association
def _g_assoc(rng, s):
    n = s["n"]
    return tuple(record(noise(rng, n, sh), s["rounding"], s["floor"]) for sh in (s["shape"], s["shape"]))


def _p_assoc(rng, args):
    return args[0], rng.permutation(args[1])


def _e_assoc(rng, s):
    a, _ = _g_assoc(rng, s)
    return a, a + 0.1 * rng.normal(size=len(a))


ASSOC = Design(
    "association", "the two variables are independent",
    {"n": Axis(N_LEVELS, 30), **_data_axes()},
    _g_assoc, _p_assoc, {"line": _e_assoc})


# --------------------------------------------------------------------------- one sample, centre 0
def _g_centre(rng, s):
    return (record(noise(rng, s["n"], s["shape"]), s["rounding"], 0),)


def _p_centre(rng, args):
    return (args[0] * rng.choice([-1.0, 1.0], size=len(args[0])),)


CENTRE = Design(
    "centre", "the population is symmetric about zero",
    {"n": Axis(N_LEVELS, 30), **_data_axes(SYMMETRIC, floor=False)},
    _g_centre, _p_centre, {"shift": lambda rng, s: (_g_centre(rng, s)[0] + 4.0,)})


# --------------------------------------------------------------------------- one population
POPULATION = Design(
    "population", "the interval should contain the true population value",
    {"n": Axis(N_LEVELS, 30), "shape": Axis(SHAPES, "normal", tag="normal", ordered=False)},
    lambda rng, s: (noise(rng, s["n"], s["shape"]),), None)


# --------------------------------------------------------------------------- normality
NORMALITY = Design(
    "normality", "the data come from a normal distribution",
    {"n": Axis(N_LEVELS, 30), "rounding": Axis((0, 0.125, 0.25, 0.5), 0, tag="continuous")},
    lambda rng, s: (record(rng.normal(size=s["n"]), s["rounding"], 0),), None,
    {"skew": lambda rng, s: (np.exp(1.5 * rng.normal(size=s["n"])),)})


# --------------------------------------------------------------------------- series in time
def _g_series(rng, s):
    n, phi = s["n"], s["memory"]
    if phi:
        e = noise(rng, n + 200, s["shape"])
        x = np.empty_like(e)
        x[0] = e[0]
        for i in range(1, len(e)):
            x[i] = phi * x[i - 1] + e[i]
        x = x[200:] * np.sqrt(1 - phi ** 2)
    else:
        x = noise(rng, n, s["shape"])
    if s["season"]:
        x = x + s["season"] * np.sin(2 * np.pi * np.arange(n) / 12)
    return (record(x, s["rounding"], s["floor"]),)


def _e_series_trend(rng, s):
    x = _g_series(rng, s)[0]
    return (x + 6.0 * np.arange(len(x)) / len(x),)


def _e_series_memory(rng, s):
    return _g_series(rng, {**s, "memory": 0.95})


def _e_series_cycle(rng, s):
    x = _g_series(rng, s)[0]
    return (x + 6.0 * np.sin(2 * np.pi * np.arange(len(x)) / 12),)


SERIES = Design(
    "series", "nothing changes over time",
    {"n": Axis((8, 10, 12, 15, 20, 30, 50, 80, 120, 200, 300), 50),
     "memory": Axis((0, 0.2, 0.4, 0.6, 0.8), 0, needs="memory"),
     "season": Axis((0, 0.5, 1.0, 2.0), 0, needs="season"), **_data_axes()},
    _g_series, lambda rng, a: (rng.permutation(a[0]),),
    {"trend": _e_series_trend, "memory": _e_series_memory, "yearly cycle": _e_series_cycle}, order_matters=True)

# --------------------------------------------------------------------------- 2 x 2 tables
def _g_table(rng, s):
    a, b = rng.binomial(s["n1"], s["rate"]), rng.binomial(s["n2"], s["rate"])
    return (np.array([[a, s["n1"] - a], [b, s["n2"] - b]]),)


def _p_table(rng, args):
    t = args[0]
    r1, r2, c1 = int(t[0].sum()), int(t[1].sum()), int(t[:, 0].sum())
    a = rng.hypergeometric(c1, r1 + r2 - c1, r1) if r1 else 0
    return (np.array([[a, r1 - a], [c1 - a, r2 - c1 + a]]),)


TABLE = Design(
    "table", "the event is equally likely in both groups",
    {"n1": Axis(N_LEVELS, 30), "n2": Axis(N_LEVELS, 30), "rate": Axis((0.5, 0.3, 0.1, 0.05, 0.02), 0.5)},
    _g_table, _p_table,
    {"difference": lambda rng, s: (np.array([[s["n1"] - 1, 1], [1, s["n2"] - 1]]),)},
    size_axes=("n1", "n2"))

DESIGNS = {d.name: d for d in (TWO, K, PAIRED, ASSOC, CENTRE, POPULATION, NORMALITY, SERIES,
                                TABLE)}


def describe(design, scenario, axes=None):
    """One plain-language line for a scenario; plain levels other than sample size are left out."""
    words = []
    for name in design.axes:
        v, plain = scenario[name], design.axes[name].plain
        if name in ("n", "n1", "n2"):
            words.append(f"{name}={v}")
        elif v == plain:
            continue
        elif name == "shape":
            words.append(f"{v} data")
        elif name == "rounding":
            words.append(f"values rounded to {v:g} SD (ties)")
        elif name == "floor":
            words.append(f"lowest {v:.0%} recorded as one value")
        elif name == "memory":
            words.append(f"memory (lag-1 autocorrelation {v:g})")
        elif name == "season":
            words.append(f"a seasonal cycle of {v:g} SD")
        elif name == "rate":
            words.append(f"event rate {v:g}")
        else:
            words.append(f"{name}={v}")
    return ", ".join(words)
