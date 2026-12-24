"""True values of population quantities, for checking confidence intervals."""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()


def _cdf(shape, x):
    if shape == "normal":
        return _N.cdf(x)
    if shape == "flat":
        return min(1.0, max(0.0, (x + 1.732) / 3.464))
    if shape == "heavy-tailed":
        t = x * 1.732
        return 0.5 + (math.atan(t / math.sqrt(3)) + t * math.sqrt(3) / (t * t + 3)) / math.pi
    if shape == "two-humped":
        return 0.5 * (_N.cdf((x + 0.95) / 0.31) + _N.cdf((x - 0.95) / 0.31))
    s, d = {"skewed": (0.6, 0.77), "very skewed": (1.2, 4.0)}[shape]
    y = x * d + 1
    return _N.cdf(math.log(y) / s) if y > 0 else 0.0


def mean(scenario):
    s = {"skewed": (0.6, 0.77), "very skewed": (1.2, 4.0)}.get(scenario["shape"])
    return (math.exp(s[0] ** 2 / 2) - 1) / s[1] if s else 0.0


def quantile(q):
    def true_quantile(scenario):
        a, b = -200.0, 200.0
        for _ in range(200):
            m = (a + b) / 2
            a, b = (m, b) if _cdf(scenario["shape"], m) < q else (a, m)
        return (a + b) / 2
    return true_quantile


median = quantile(0.5)
