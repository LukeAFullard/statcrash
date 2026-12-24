"""Second set of correct tests, written after the tool was frozen and never used to tune it."""
import numpy as np
from scipy import special as sp


def _midranks(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def brunner_munzel(a, b):
    n, m = len(a), len(b)
    r = _midranks(np.concatenate([a, b]))
    ra, rb = r[:n], r[n:]
    da = ra - _midranks(a) - ra.mean() + (n + 1) / 2
    db = rb - _midranks(b) - rb.mean() + (m + 1) / 2
    sa, sb = (da ** 2).sum() / (n - 1), (db ** 2).sum() / (m - 1)
    w = n * m * (rb.mean() - ra.mean()) / ((n + m) * np.sqrt(n * sa + m * sb))
    df = (n * sa + m * sb) ** 2 / ((n * sa) ** 2 / (n - 1) + (m * sb) ** 2 / (m - 1))
    return 2 * sp.stdtr(df, -abs(w))


def spearman(a, b):
    n = len(a)
    x, y = _midranks(a), _midranks(b)
    x, y = x - x.mean(), y - y.mean()
    r = (x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum())
    t = r * np.sqrt((n - 2) / ((1 - r) * (1 + r)))
    return 2 * sp.stdtr(n - 2, -abs(t))


def signed_rank(a, b):
    d = a - b
    d = d[d != 0]
    n = len(d)
    r = _midranks(abs(d))
    w = r[d > 0].sum()
    var = (r ** 2).sum() / 4
    z = (w - n * (n + 1) / 4) / np.sqrt(var)
    return 2 * sp.ndtr(-abs(z))


def brown_forsythe(a, b):
    n, m = len(a), len(b)
    x, y = abs(a - np.median(a)), abs(b - np.median(b))
    v = ((x - x.mean()) ** 2).sum() + ((y - y.mean()) ** 2).sum()
    grand = (x.sum() + y.sum()) / (n + m)
    f = (n * (x.mean() - grand) ** 2 + m * (y.mean() - grand) ** 2) * (n + m - 2) / v
    return sp.fdtrc(1, n + m - 2, f)


def chi_square(t):
    N = t.sum()
    e = np.outer(t.sum(axis=1), t.sum(axis=0)) / N
    c = ((t - e) ** 2 / e).sum()
    return sp.chdtrc(1, c)


def slope_test(x):
    n = len(x)
    t = np.arange(n) - (n - 1) / 2
    b = (t * x).sum() / (t ** 2).sum()
    e = x - x.mean() - b * t
    se = np.sqrt((e ** 2).sum() / (n - 2) / (t ** 2).sum())
    return 2 * sp.stdtr(n - 2, -abs(b / se))


DESIGN = {"brunner_munzel": "two-sample", "spearman": "association", "signed_rank": "paired",
          "brown_forsythe": "two-sample", "chi_square": "table", "slope_test": "series"}
