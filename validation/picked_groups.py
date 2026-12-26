"""Does check_claim(..., by=) tell a picked group from one that really changed? The truth is known here, because the tables are made up.

    python validation/picked_groups.py [seconds] [first seed]

Every table has 5 to 50 regions of very different size, and a movement that all of them share. In the first part no region moves away from
the others for good, and the claim is about the region with the largest rise, or the largest rise or fall from the start year that suits it
best. In the second part one region has a change of its own, and the claim is about that one. The size of that change is given in standard
errors of the difference between two years.
"""

import multiprocessing as mp
import sys
import time
from collections import Counter

import numpy as np

import statcrash as sc

NAMES = [a + b for a in ("Nor", "Sud", "Wes", "Ost", "Mid", "Hal", "Ker", "Lan", "Tor", "Bel") for b in ("dale", "ford", "by", "ham", "wick")]
KINDS = ["jump about", "return slowly", "wander", "wander + error", "differ in kind", "counts", "a few wild years"]


def table(kind, rng):
    """(regions x years, error of one year for each region)"""
    k, n = int(rng.choice([5, 12, 25, 50])), int(rng.integers(12, 45))
    e = rng.standard_normal((k, n + 40))
    if kind == "a few wild years":
        e = np.where(rng.random(e.shape) < 0.05, 4 * e, e)
    slow = e.copy()
    for i in range(1, n + 40):
        slow[:, i] += 0.6 * slow[:, i - 1]
    walk = np.cumsum(e, axis=1)
    x = {"return slowly": slow, "wander": walk, "wander + error": 0.4 * walk + rng.standard_normal(e.shape)}.get(kind, e)
    if kind == "differ in kind":
        x = np.where((np.arange(k) % 3)[:, None] == 0, e, np.where((np.arange(k) % 3)[:, None] == 1, slow, walk))
    x = x[:, 40:] - x[:, 40:41]
    all_of_them = np.cumsum(rng.normal(rng.choice([-0.01, 0, 0.02]), 0.02, n))
    size = np.exp(rng.uniform(np.log(30), np.log(30000), k))
    noise = np.exp(rng.normal(np.log(0.05), 0.5, k))
    return size, all_of_them, noise, x, k, n


def job(a):
    seconds, seed = a
    rng, c, end = np.random.default_rng([seed, 5]), Counter(), time.time() + seconds
    while time.time() < end:
        kind = str(rng.choice(KINDS))
        size, together, noise, x, k, n = table(kind, rng)
        extra = float(rng.choice([0, 0, 0, 4, 8]))
        b, g = int(rng.integers(1, n - 5)), int(rng.integers(k))
        if kind == "counts":
            noise = 1 / np.sqrt(size)
        own = np.zeros((k, n))
        if extra:
            own[g] = np.sqrt(2) * noise[g] * extra * np.clip((np.arange(n) - b) / (n - 1 - b), 0, 1)
        level = size[:, None] * np.exp(together + own)
        y = rng.poisson(level).astype(float) if kind == "counts" else level * np.exp(noise[:, None] * x)
        way = "one region, any start"
        if not extra:
            with np.errstate(all="ignore"):
                if rng.random() < 0.5:
                    g = int(np.nanargmax(y[:, -1] / y[:, b]))
                else:
                    ratio = np.abs(np.log(y[:, -1:] / y[:, 1:-5]))
                    g, b = (int(i) for i in np.unravel_index(np.nanargmax(np.where(np.isfinite(ratio), ratio, -1)), ratio.shape))
                    b, way = b + 1, "region and start picked"
        if not (y[g, b] > 0 and y[g, -1] > 0) or y[g, -1] == y[g, b]:
            continue
        change = 100 * (y[g, -1] / y[g, b] - 1)
        first = int(rng.integers(1960, 1985))
        rows = {"region": np.repeat(NAMES[:k], n), "year": np.tile(np.arange(first, first + n), k), "cases": y.ravel()}
        r = sc.check_claim(f"Cases in {NAMES[g]} are {'up' if change > 0 else 'down'} {abs(change):.1f}% since {first + b}", rows, by="region")
        c[(f"own change of {extra:g} errors" if extra else way), kind, r.group.answer] += 1
        c["number", "", r.number] += 1
    return c


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 50
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    with mp.Pool(4) as pool:
        c = sum(pool.map(job, [(seconds, seed + i) for i in range(4)]), Counter())
    print(f"python validation/picked_groups.py {seconds:g} {seed}\n\nThe number: {({k[2]: v for k, v in c.items() if k[0] == 'number'})}\n")
    answers = ["yes", "perhaps", "no", "shared", "too few"]
    print(f"{'DOES IT STAND OUT?':44}{'claims':>8}" + "".join(f"{a:>10}" for a in answers))
    for part in ("one region, any start", "region and start picked", "own change of 4 errors", "own change of 8 errors"):
        for kind in [*KINDS, "ALL"]:
            row = [sum(v for k, v in c.items() if k[0] == part and k[2] == a and kind in (k[1], "ALL")) for a in answers]
            print(f"{part + ', ' + kind:44}{sum(row):>8}" + "".join(f"{v / max(1, sum(row)):>10.0%}" for v in row))
        print()
