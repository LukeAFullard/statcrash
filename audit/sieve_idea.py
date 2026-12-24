"""An idea for MannKS: rebuild trend-free series from a fitted lag-1 model instead of from blocks.

Blocks of a short record cannot hold strong memory, so the block bootstrap underestimates how far S wanders. The
sieve version removes the Sen line, estimates the lag-1 autocorrelation with a small-sample correction, and simulates
trend-free series with that memory from the record's own shocks. Evenly spaced values without non-detects only.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymannkendall as pmk
from trend_memory import mannks

from statcrash.engine import quiet


def scores(X):
    """Mann-Kendall S for every row."""
    s = np.zeros(len(X))
    for k in range(1, X.shape[1]):
        s += np.sign(X[:, k:] - X[:, :-k]).sum(axis=1)
    return s


def sieve_p(x, rng, B=400):
    n, t = len(x), np.arange(len(x))
    i, j = np.triu_indices(n, 1)
    r = x - np.median((x[j] - x[i]) / (j - i)) * t
    r = r - r.mean()
    phi = np.sum(r[1:] * r[:-1]) / np.sum(r * r)
    phi = float(np.clip((phi + 2 / n) / (1 - 4 / n), 0, 0.98))     # undoes the usual bias after removing a line
    e = r[1:] - phi * r[:-1]
    e = rng.choice(e - e.mean(), size=(B, n + 100))
    y = np.zeros((B, n + 100))
    y[:, 0] = e[:, 0] / np.sqrt(1 - phi ** 2)
    for k in range(1, n + 100):
        y[:, k] = phi * y[:, k - 1] + e[:, k]
    return (1 + np.sum(np.abs(scores(y[:, 100:])) >= abs(scores(x[None])[0]))) / (B + 1)


def series(rng, n, kind):
    """Trend-free series with sd 1. All but the first group break the lag-1 assumption or the bell shape."""
    m = n + 300
    e = rng.normal(size=m)
    if kind.startswith("skewed"):
        e = np.exp(e) - np.exp(0.5)
    phi = {"lag-1, 0": 0, "lag-1, 0.4": 0.4, "lag-1, 0.6": 0.6, "lag-1, 0.8": 0.8, "skewed, lag-1, 0.6": 0.6, "slow memory plus noise": 0.9,
           "two lags": 0.5}[kind]
    y = np.zeros(m)
    for k in range(2, m):
        y[k] = phi * y[k - 1] + (0.3 * y[k - 2] if kind == "two lags" else 0) + e[k]
    y = y[300:]
    if kind == "slow memory plus noise":
        y = y * np.sqrt(1 - phi ** 2) + rng.normal(size=n)
    return y / (y.std() if kind.startswith("skewed") else 1)


KINDS = ["lag-1, 0", "lag-1, 0.4", "lag-1, 0.6", "lag-1, 0.8", "skewed, lag-1, 0.6", "two lags", "slow memory plus noise"]
M = {"MannKS block_bootstrap": lambda x, rng: mannks("block_bootstrap", x),
     "pre_whitening": lambda x, rng: pmk.pre_whitening_modification_test(x).p,
     "sieve bootstrap": sieve_p}


def job(a):
    n, kind, rise, seed, m = a
    rng = np.random.default_rng([n, KINDS.index(kind), int(rise * 10), seed])
    hits = dict.fromkeys(M, 0)
    for _ in range(m):
        x = series(rng, n, kind) + rise * np.linspace(0, 1, n)
        for k, f in M.items():
            with quiet():
                hits[k] += f(x.copy(), rng) <= 0.05
    return (n, kind, rise), m, hits


if __name__ == "__main__":
    sims, workers = int(sys.argv[1]), int(sys.argv[2])
    cases = [(120, k, 0) for k in KINDS] + [(120, "lag-1, 0", 1.0), (120, "lag-1, 0.4", 1.5), (120, "lag-1, 0.6", 2.5)]
    tot = {c: [0, dict.fromkeys(M, 0)] for c in cases}
    with ProcessPoolExecutor(workers) as ex:
        for c, m, h in ex.map(job, [(*c, s, 20) for s in range(sims // 20) for c in cases]):
            tot[c][0] += m
            for k in M:
                tot[c][1][k] += h[k]
    Path(__file__).with_name("sieve_idea.json").write_text(json.dumps(
        [{"n": c[0], "kind": c[1], "rise": c[2], "sims": m, "rate": {k: h[k] / m for k in M}} for c, (m, h) in tot.items()], indent=1))
    print(f"n = 120, {sims} series each" + " " * 20 + "".join(f"{k:>26}" for k in M))
    for (n, k, rise), (m, h) in tot.items():
        print(f"{k + (f', real rise of {rise:g}' if rise else ', no trend'):46s}" + "".join(f"{h[q] / m:26.1%}" for q in M))
