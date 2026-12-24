"""False alarms of cramervonmises_2samp with ties: SciPy now, and with T computed from its definition.

Both groups always come from the same population. Needs numpy and scipy 1.18.
"""
import numpy as np
from scipy import stats
from scipy.stats._hypotests import _cdf_cvm_inf


def t_definition(a, b, midpoint):
    """T = nm/N^2 * sum over the pooled sample of (F - G)^2 (Anderson 1962), valid with ties.

    ``midpoint`` reads F and G at the middle of each jump, which is what midranks correspond to. The added 1/(4N) makes
    it equal to the usual T when nothing is tied.
    """
    a, b = np.sort(a), np.sort(b)
    z = np.concatenate([a, b])
    n, m, N = len(a), len(b), len(z)
    F, G = np.searchsorted(a, z, "right") / n, np.searchsorted(b, z, "right") / m
    if not midpoint:
        return n * m / N ** 2 * np.sum((F - G) ** 2)
    F, G = (F + np.searchsorted(a, z, "left") / n) / 2, (G + np.searchsorted(b, z, "left") / m) / 2
    return n * m / N ** 2 * np.sum((F - G) ** 2) + 1 / (4 * N)


def p_asymptotic(t, n, m):
    """SciPy's own normalisation and limiting distribution."""
    k, N = n * m, n + m
    et = (1 + 1 / N) / 6
    vt = (N + 1) * (4 * k * N - 3 * (n * n + m * m) - 2 * k) / (45 * N ** 2 * 4 * k)
    tn = 1 / 6 + (t - et) / np.sqrt(45 * vt)
    return 1.0 if tn < 0.003 else max(0.0, 1.0 - float(_cdf_cvm_inf(np.float64(tn), xp=np)))


def fixed(a, b):
    """The asymptotic p-value with the midpoint version of T."""
    return p_asymptotic(t_definition(a, b, True), len(a), len(b))


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    gap = 0.0
    for n, m in ((30, 45), (100, 40), (8, 200)):
        x, y = rng.normal(size=n), rng.normal(size=m)
        r = stats.cramervonmises_2samp(x, y, method="asymptotic")
        for mid in (False, True):
            t = t_definition(x, y, mid)
            gap = max(gap, abs(t - r.statistic), abs(p_asymptotic(t, n, m) - r.pvalue))
    print(f"without ties, largest difference from SciPy in T or p: {gap:.1e}\n")
    print("| sizes | tied | SciPy now | T from its definition | midpoint version |\n|---|---|---|---|---|")
    for n, m in ((100, 40), (30, 10), (70, 70)):
        for tied in (0, 0.3, 0.5, 0.7):
            cut = stats.norm.ppf(tied) if tied else -np.inf
            hits = np.zeros(3)
            for _ in range(2000):
                x, y = np.maximum(rng.normal(size=n), cut), np.maximum(rng.normal(size=m), cut)
                hits += [stats.cramervonmises_2samp(x, y, method="asymptotic").pvalue <= 0.05,
                         p_asymptotic(t_definition(x, y, False), n, m) <= 0.05,
                         p_asymptotic(t_definition(x, y, True), n, m) <= 0.05]
            print(f"| {n} / {m} | {tied:.0%} | " + " | ".join(f"{h / 2000:.1%}" for h in hits) + " |")
