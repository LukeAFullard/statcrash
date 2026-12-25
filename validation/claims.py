"""Is check_claim right? Series are made up from known recipes, so it is known whether anything lasting happens in them.

    python validation/claims.py [seconds] [first seed]

* Nothing lasting: the series jumps about a fixed level, returns to it slowly, wanders, or wanders with an error on every value. A change that
  is called "more than ordinary ups and downs" is then a false alarm. The start is any year, or the one that gives the largest change.
* A real rise: a straight line plus an error in every year. Being called ordinary is then a miss.
* A pause: a rise that goes on, and one that has stopped. "It has not risen since ..." from the start that suits this best.
* The number: every claim is written as a sentence from the numbers in the table, rounded, or made wrong on purpose.
"""

import multiprocessing as mp
import sys
import time
from collections import Counter

import numpy as np

import statcrash as sc

KINDS = ["jumps about", "returns slowly", "wanders", "keeps going", "wanders + error"]


def follow(e, a):
    x = e.copy()
    x[0] /= np.sqrt(1 - a * a)
    for i in range(1, len(e)):
        x[i] += a * x[i - 1]
    return x


def nothing(kind, n, rng):
    e = rng.standard_normal(n) if rng.random() < 0.6 else rng.standard_t(3, n) / 1.7
    if kind == "jumps about":
        return e
    if kind == "returns slowly":
        return follow(e, rng.choice([0.4, 0.6, 0.8]))
    if kind == "wanders":
        return np.cumsum(e)
    if kind == "keeps going":
        return np.cumsum(follow(e, 0.5))
    return np.cumsum(rng.choice([0.2, 0.5, 1.0]) * rng.standard_normal(n)) + e


def table(x, rng):
    """In years, and above zero, as public series are."""
    y = np.exp(x * rng.choice([0.03, 0.1])) * 50 if rng.random() < 0.5 else 200 + 3 * x
    first = 2025 - len(x)
    return {first + i: float(v) for i, v in enumerate(y)}


def sentence(t, start, rng, wrong=False):
    years = sorted(t)
    a, z = t[start], t[years[-1]]
    p = 100 * abs(z / a - 1)
    if wrong:
        p = p * rng.choice([0.5, 0.7, 1.4, 2.0])
    digits = 0 if p >= 10 else 1 if p >= 1 else 2
    up = z > a
    word = rng.choice(["has risen by", "is up", "increased by"] if up else ["has fallen by", "is down", "dropped by"])
    said = f"It {word} {p:.{digits}f}{rng.choice(['%', ' per cent', ' percent'])} since {start}"
    off = abs(float(f"{p:.{digits}f}") - 100 * abs(z / a - 1))
    return said, off


def work(job):
    seconds, seed = job
    rng, c, end = np.random.default_rng([seed, 41]), Counter(), time.time() + seconds
    while time.time() < end:
        n, part = int(rng.choice([15, 30, 60, 120])), rng.random()
        if part < 0.6:
            kind, picked = str(rng.choice(KINDS)), rng.random() < 0.4
            t = table(nothing(kind, n, rng), rng)
            years = sorted(t)
            last = np.log(t[years[-1]])
            start = max(years[:-3], key=lambda y: abs(last - np.log(t[y]))) if picked else int(rng.choice(years[:-3]))
            wrong = rng.random() < 0.3
            said, off = sentence(t, start, rng, wrong)
            r = sc.check_claim(said, t)
            key = ("nothing", kind, n, "picked" if picked else "any")
            change = 100 * abs(t[years[-1]] / t[start] - 1)
            if wrong and off > max(0.15 * change, 1):
                c["number", "wrong", r.number] += 1
            elif not wrong:
                c["number", "right", r.number] += 1
        elif part < 0.8:
            size, picked = float(rng.choice([3, 6, 12])), rng.random() < 0.4
            e = rng.standard_normal(n)
            t = table(size * np.arange(n) / (n - 1) + e, rng)
            years = sorted(t)
            early = years[: max(3, n // 5)]
            start = early[int(np.argmin(e[: len(early)]))] if picked else int(rng.choice(early))
            if t[years[-1]] <= t[start]:
                continue
            r = sc.check_claim(sentence(t, start, rng)[0], t)
            key = ("rise", size, n, "picked" if picked else "any")
        else:
            stopped = rng.random() < 0.5
            n = int(rng.choice([60, 120]))
            m = int(rng.choice([10, 20]))
            line = np.minimum(np.arange(n), n - 1 - m if stopped else n) * float(rng.choice([0.1, 0.2, 0.4]))
            x = line + rng.standard_normal(n)
            t = {2025 - n + i: float(100 + v) for i, v in enumerate(x)}
            start = 2024 - m
            r = sc.check_claim(f"It has not risen since {start}", t)
            if r.number == "wrong":
                continue
            key = ("pause", "stopped" if stopped else "goes on", m, "")
        c[key + ("n",)] += 1
        c[key + (r.ups_and_downs,)] += 1
        c[key + (r.start_year in ("decides", "helps") and "start stands out",)] += 1
    return c


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    with mp.Pool(4) as pool:
        c = sum(pool.map(work, [(seconds, seed + i) for i in range(4)]), Counter())
    print(f"python validation/claims.py {seconds:g} {seed}\n")
    print("THE NUMBER")
    for truth in ("right", "wrong"):
        row = {k[2]: v for k, v in c.items() if k[:2] == ("number", truth)}
        print(f"  claims with a {truth} number: {sum(row.values())}, called " + ", ".join(f"{k} {v}" for k, v in sorted(row.items())))

    def share(keys, what):
        n = sum(c[k + ("n",)] for k in keys)
        return f"{100 * sum(c[k + (w,)] for k in keys for w in what) / max(1, n):3.0f}%", n

    show = ["more", "unless picked", "unclear", "ordinary", "start stands out"]
    head = f"{'number':>8} " + " ".join(f"{w:>16}" for w in show)

    def line(name, keys):
        print(f"  {name:34}{share(keys, ['more'])[1]:>8} " + " ".join(f"{share(keys, [w])[0]:>16}" for w in show))

    sizes = (15, 30, 60, 120)
    print("\nNOTHING LASTING HAPPENS ('more' is a false alarm)\n" + " " * 36 + head)
    for how in ("any", "picked"):
        for kind in KINDS:
            line(f"{kind}, {how} start", [("nothing", kind, n, how) for n in sizes])
        line(f"ALL, {how} start", [("nothing", kind, n, how) for kind in KINDS for n in sizes])
    print("\nA REAL RISE, in errors of a single year ('ordinary' is a miss)\n" + " " * 36 + head)
    for how in ("any", "picked"):
        for size in (3.0, 6.0, 12.0):
            for few, ns in (("15-30 years", (15, 30)), ("60-120 years", (60, 120))):
                line(f"{size:g}, {few}, {how} start", [("rise", size, n, how) for n in ns])
    print("\n'IT HAS NOT RISEN SINCE' ('ordinary': does not show that the rise stopped)\n" + " " * 36 + head)
    for truth in ("goes on", "stopped"):
        for m in (10, 20):
            line(f"the rise {truth}, {m} years", [("pause", truth, m, "")])
