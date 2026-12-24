"""Small, correct implementations of common tests. ``planted_bugs.py`` breaks them one edit at a time."""
import numpy as np
from scipy import special as sp


def t_test(a, b):
    n, m = len(a), len(b)
    v = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
    t = (a.mean() - b.mean()) / np.sqrt(v / (n + m - 2) * (1 / n + 1 / m))
    return 2 * sp.stdtr(n + m - 2, -abs(t))


def welch(a, b):
    n, m = len(a), len(b)
    u, v = a.var(ddof=1) / n, b.var(ddof=1) / m
    t = (a.mean() - b.mean()) / np.sqrt(u + v)
    df = (u + v) ** 2 / (u ** 2 / (n - 1) + v ** 2 / (m - 1))
    return 2 * sp.stdtr(df, -abs(t))


def _midranks(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv], cnt


def rank_sum(a, b):
    n, m = len(a), len(b)
    N = n + m
    r, ties = _midranks(np.concatenate([a, b]))
    u = r[:n].sum() - n * (n + 1) / 2
    var = n * m / 12 * (N + 1 - (ties ** 3 - ties).sum() / (N * (N - 1)))
    z = (abs(u - n * m / 2) - 0.5) / np.sqrt(var)
    return min(1.0, 2 * sp.ndtr(-z))


def kruskal(a, b, c):
    g = [a, b, c]
    N = sum(len(x) for x in g)
    r, ties = _midranks(np.concatenate(g))
    s, i = 0.0, 0
    for x in g:
        s += r[i:i + len(x)].sum() ** 2 / len(x)
        i += len(x)
    h = 12 / (N * (N + 1)) * s - 3 * (N + 1)
    h /= 1 - (ties ** 3 - ties).sum() / (N ** 3 - N)
    return sp.chdtrc(2, h)


def paired_t(a, b):
    d = a - b
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return 2 * sp.stdtr(n - 1, -abs(t))


def pearson(a, b):
    n = len(a)
    r = ((a - a.mean()) * (b - b.mean())).sum() / np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum())
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    return 2 * sp.stdtr(n - 2, -abs(t))


def mann_kendall(x):
    n = len(x)
    s = 0.0
    for k in range(1, n):
        s += np.sign(x[k:] - x[:-k]).sum()
    _, ties = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - (ties * (ties - 1) * (2 * ties + 5)).sum()) / 18
    z = (s - np.sign(s)) / np.sqrt(var)
    return 2 * sp.ndtr(-abs(z))


def anova(a, b, c):
    g = [a, b, c]
    N = sum(len(x) for x in g)
    grand = sum(x.sum() for x in g) / N
    between = sum(len(x) * (x.mean() - grand) ** 2 for x in g) / 2
    within = sum(((x - x.mean()) ** 2).sum() for x in g) / (N - 3)
    return sp.fdtrc(2, N - 3, between / within)


DESIGN = {"t_test": "two-sample", "welch": "two-sample", "rank_sum": "two-sample", "kruskal": "k-sample",
          "paired_t": "paired", "pearson": "association", "mann_kendall": "series", "anova": "k-sample"}
