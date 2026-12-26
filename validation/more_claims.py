"""Are the many kinds of claims read and checked correctly? The truth is worked out here from the table, without statcrash.

    python validation/more_claims.py [seconds] [first seed]

A made-up monthly series is put into one of three tables: by month, by quarter or by year. Then a sentence is written about it, in one of the ways
that news and politicians use. In half of the cases the sentence is wrong on purpose, by far more than rounding. Series are flat, rising or
seasonal, and end in any month.
"""

import multiprocessing as mp
import sys
import time
from collections import Counter

import numpy as np

import statcrash as sc

MONTHS = "January February March April May June July August September October November December".split()
QUARTERS = "first second third fourth".split()


class Table:
    def __init__(self, rng):
        self.rng = rng
        n = int(rng.integers(60, 200))
        e = rng.standard_normal(n)
        x = np.cumsum(e) if rng.random() < 0.6 else e
        x = 0.01 * x + rng.choice([0, 0, 0.002, -0.002]) * np.arange(n) + rng.choice([0, 0, 0.1]) * np.sin(np.arange(n) * np.pi / 6)
        self.first = 12 * int(rng.integers(1990, 2006)) + int(rng.integers(12))
        self.y = np.round(rng.choice([80.0, 5000.0]) * np.exp(x), 3)
        self.k = self.first + np.arange(n)

    def monthly(self):
        return {f"{k // 12}-{k % 12 + 1:02d}": v for k, v in zip(self.k, self.y)}, dict(zip(self.k.tolist(), self.y))

    def grouped(self, size):
        """The average of every whole year or quarter."""
        out = {}
        for g in sorted(set((self.k // size).tolist())):
            part = self.y[self.k // size == g]
            if len(part) == size:
                out[g] = float(part.mean())
        return out


def size(v):
    """A change as people write it."""
    return f"{abs(v):.0f}" if abs(v) >= 10 else f"{abs(v):.1f}"


def way(rng, up):
    return str(rng.choice(["rose by", "increased by", "were up", "grew by", "climbed"] if up else ["fell by", "dropped by", "were down", "declined by", "decreased by"]))


def claim(t, rng):
    """(kind, sentence, table, is it true?) or None when there is nothing to say about this table."""
    wrong = rng.random() < 0.5
    kind = str(rng.choice(["rate", "quarter", "month", "year to", "year ending", "biggest", "first", "run", "run of years", "record", "level", "values", "from last year", "threshold", "more than"]))
    off = float(rng.choice([0.4, 1.8])) if wrong else 1.0
    name = str(rng.choice(["Sales", "House prices", "Exports", "Visits"]))
    dates, by_month = t.monthly()
    ks = sorted(by_month)
    last = ks[-1]
    if kind == "rate":
        years = t.grouped(12)
        g = sorted(years)
        a, b = g[0] + int(rng.integers(3)), g[-1]
        r = 100 * ((years[b] / years[a]) ** (1 / (b - a)) - 1)
        if abs(r) < 0.3:
            return None
        x = np.array([years[i] for i in range(a, b + 1)])
        line = 100 * (np.exp(np.polyfit(range(b - a + 1), np.log(x), 1)[0]) - 1)
        said = size(off * r)
        true = min(abs(abs(r) - float(said)), abs(np.sign(r) * line - float(said))) <= 0.05
        if not true and min(abs(abs(r) - float(said)), abs(np.sign(r) * line - float(said))) < 0.15 * abs(r) + 0.05:
            return None
        end = str(rng.choice(["a year", "per year", "each year"]))
        return kind, f"{name} {way(rng, r > 0)} {said}% {end} between {a} and {b}", years, true
    if kind == "quarter":
        q = t.grouped(3)
        g = sorted(q)
        b = int(rng.choice(g[5:]))
        back = int(rng.choice([1, 4]))
        r = 100 * (q[b] / q[b - back] - 1)
        if abs(r) < 0.3:
            return None
        said = size(off * r)
        words = {1: ["on the previous quarter", "quarter on quarter", "compared with the previous quarter"], 4: ["on a year earlier", "year on year", "compared with the same quarter a year earlier"]}[back]
        table = {f"{k // 4} Q{k % 4 + 1}": v for k, v in q.items()} if rng.random() < 0.5 else dates
        return kind, f"{name} {way(rng, r > 0)} {said}% in the {QUARTERS[b % 4]} quarter of {b // 4} {rng.choice(words)}", table, not wrong
    if kind in ("month", "from last year", "year to"):
        b = int(rng.choice(ks[13:]))
        back = 1 if kind == "month" and rng.random() < 0.5 else 12
        r = 100 * (by_month[b] / by_month[b - back] - 1)
        other = 100 * (by_month[b] / by_month[b - 13 + back] - 1)
        said = size(off * r)
        if abs(r) < 0.3:
            return None
        date = f"{MONTHS[b % 12]} {b // 12}"
        if b > last - 12 and rng.random() < 0.5:
            date = MONTHS[b % 12]  # the last one in the table
        if kind == "month":
            open_ = rng.random() < 0.4
            words = "" if open_ else {1: " on the previous month", 12: " on the same month a year earlier"}[back]
            if open_ and wrong and np.sign(other) == np.sign(r) and abs(abs(other) - float(said)) < 0.3 * abs(other) + 0.1:
                return None
            return kind, f"{name} {way(rng, r > 0)} {said}% in {date}{words}", dates, not wrong
        if kind == "year to":
            y = t.y
            i = b - t.first
            if wrong and i >= 23:
                r12 = 100 * (y[i - 11: i + 1].mean() / y[i - 23: i - 11].mean() - 1)
                if np.sign(r12) == np.sign(r) and abs(abs(r12) - float(said)) < 0.3 * abs(r12) + 0.1:
                    return None
            return kind, f"{name} {way(rng, r > 0)} {said}% in the {rng.choice(['year', '12 months'])} to {date}", dates, not wrong
        v, w = by_month[b], by_month[b - 12]
        return kind, f"{name} were {v * (off if wrong else 1):,.0f} in {date}, {'up' if v > w else 'down'} {size(r)}% from a year earlier", dates, not wrong
    if kind == "run of years":  # June against June in a table with months
        n = int(rng.integers(2, 5))
        b = int(rng.choice(ks[12 * n:]))
        up = bool(by_month[b] > by_month[b - 12]) != (rng.random() < 0.15)
        true = all((by_month[b - 12 * i] - by_month[b - 12 * i - 12]) * (1 if up else -1) > 0 for i in range(n))
        month, year = MONTHS[b % 12], b // 12
        if rng.random() < 0.5:
            return kind, f"{name} have {'risen' if up else 'fallen'} every year between {month} {year - n} and {month} {year}", dates, true
        return kind, f"{name} {'rose' if up else 'fell'} for the {['second', 'third', 'fourth'][n - 2]} year in a row in {month} {year}", dates, true
    if kind == "year ending":
        i = int(rng.integers(23, len(ks)))
        now, then = t.y[i - 11: i + 1].mean(), t.y[i - 23: i - 11].mean()
        r = 100 * (now / then - 1)
        said = size(off * r)
        if abs(r) < 0.3:
            return None
        k = ks[i]
        if wrong and np.sign(by_month[k] - by_month[k - 12]) == np.sign(r) and abs(abs(100 * (by_month[k] / by_month[k - 12] - 1)) - float(said)) < 0.3 * abs(r) + 0.3:
            return None
        return kind, f"{name} {way(rng, r > 0)} {said}% in the year ending {MONTHS[k % 12]} {k // 12} compared with the previous year", dates, not wrong
    grain = str(rng.choice(["year", "quarter", "month"]))
    v = t.grouped({"year": 12, "quarter": 3, "month": 1}[grain])
    g = sorted(v)
    per = {"year": 1, "quarter": 4, "month": 12}[grain]
    if kind in ("biggest", "first", "run", "record", "threshold"):
        table = {"year": {str(k): x for k, x in v.items()}, "month": dates, "quarter": {f"{k // 4} Q{k % 4 + 1}": x for k, x in v.items()}}[grain]
        e = g[-1]
        moves = {k: v[k] - v[k - 1] for k in g[1:]}
        shares = {k: v[k] / v[k - 1] - 1 for k in g[1:]}
        adverb = {"year": "annual", "quarter": "quarterly", "month": "monthly"}[grain]
        up = bool(rng.random() < 0.5)
        since = int(rng.integers(g[0] // per + 1, e // per))
        window = [k for k in g[1:] if k // per > since and k < e]
        if len(window) < 1:
            return None
        s = 1 if up else -1
        if kind == "biggest":
            true = s * moves[e] > 0 and (all(s * moves[e] >= s * moves[k] for k in window) or all(s * shares[e] >= s * shares[k] for k in window))
            return kind, f"This is the biggest {adverb} {'rise' if up else 'fall'} since {since}", table, true
        if kind == "first":
            true = s * moves[e] > 0 and all(s * moves[k] <= 0 for k in window)
            return kind, f"This is the first {adverb} {'rise' if up else 'fall'} in {name.lower()} since {since}", table, true
        if kind == "run":
            n = int(rng.integers(2, 4))
            true = all(s * moves[k] > 0 for k in g[-n:])
            words = {2: "second", 3: "third"}[n]
            return kind, f"{name} {'rose' if up else 'fell'} for the {words} {grain} in a row", table, true
        if kind == "threshold":  # above 90 for the first time since 2012
            x = np.array([v[k] for k in g])
            if s * (v[e] - np.median(x)) <= 0:
                return None
            level = float(f"{v[e] - s * rng.choice([0.002, 0.01, 0.03]) * v[e]:.3g}")
            window = [k for k in g if k // per > since and k < e]
            if not window or min(abs(x / level - 1)) < 1e-4:
                return None
            true = s * v[e] >= s * level and all(s * v[k] < s * level for k in window)
            if grain != "year" and not true:  # the sentence may also be about whole years: leave it out if it is right for those
                w = t.grouped(12)
                h = [k for k in sorted(w) if k > since]
                if h and s * w[h[-1]] >= s * level and all(s * w[k] < s * level for k in h[:-1]):
                    return None
            return kind, f"{name} are {'above' if up else 'below'} {level:,g} for the first time since {since}", table, true
        if grain != "year":
            return None
        years = v
        window = [k for k in g if since < k < e]
        true = all(s * years[e] >= s * years[k] for k in window)
        return kind, f"{name} are at their {'highest' if up else 'lowest'} since {since}", table, true
    b = int(rng.choice(g[1:]))
    date = {"year": f"{b}", "quarter": f"the {QUARTERS[b % 4]} quarter of {b // 4}", "month": f"{MONTHS[b % 12]} {b // 12}"}[grain]
    if kind == "level":
        return kind, f"{name} {rng.choice(['were', 'reached', 'stood at'])} {v[b] * (off if wrong else 1):,.1f} in {date}", dates if grain != "year" else {str(k): x for k, x in v.items()}, not wrong
    if kind == "more than":
        up = bool(rng.random() < 0.5)
        x = v[b] * (1 - (0.04 if up else -0.04) * (-3 if wrong else 1))
        words = ["topped", "were more than", "exceeded"] if up else ["were less than", "were below", "were under"]
        return kind, f"{name} {rng.choice(words)} {x:,.1f} in {date}", dates if grain != "year" else {str(k): q for k, q in v.items()}, not wrong
    a, z = v[b - 1], v[b]
    if abs(z / a - 1) < 0.01:
        return None
    before = {"year": f"{b - 1}", "quarter": f"the {QUARTERS[(b - 1) % 4]} quarter of {(b - 1) // 4}", "month": f"{MONTHS[(b - 1) % 12]} {(b - 1) // 12}"}[grain]
    x = z * (1 + (0.3 if z > a else -0.3)) if wrong else z
    verb = "rose" if z > a else "fell"
    text = str(rng.choice([f"{name} {verb} from {a:,.1f} in {before} to {x:,.1f} in {date}", f"{name} {verb} to {x:,.1f} in {date} from {a:,.1f} in {before}",
                           f"{name} were {x:,.1f} in {date}, {'up' if z > a else 'down'} from {a:,.1f} in {before}"]))
    return kind, text, dates if grain != "year" else {str(k): q for k, q in v.items()}, not wrong


def work(job):
    seconds, seed = job
    rng, c, odd, end = np.random.default_rng([seed, 77]), Counter(), [], time.time() + seconds
    while time.time() < end:
        got = claim(Table(rng), rng)
        if got is None:
            continue
        kind, text, table, true = got
        try:
            r = sc.check_claim(text, table)
            state = r.number
        except ValueError as e:
            r, state = str(e).splitlines()[0], "not read"
        c[kind, true, state] += 1
        if state not in (("right",) if true else ("wrong",)) and len(odd) < 60:
            odd.append((kind, text, true, state, str(r).split("\n\n2.")[0]))
    return c, odd


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 50
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    with mp.Pool(4) as pool:
        got = pool.map(work, [(seconds, seed + i) for i in range(4)])
    c = sum((g[0] for g in got), Counter())
    states = ["right", "nearly right", "wrong", "cannot be checked", "not read"]
    print(f"python validation/more_claims.py {seconds:g} {seed}\n\n{'kind of claim':16}{'in truth':10}{'number':>8} " + "".join(f"{s:>19}" for s in states))
    for kind in dict.fromkeys(k[0] for k in sorted(c)):
        for true in (True, False):
            row = [c[kind, true, s] for s in states]
            print(f"{kind:16}{'right' if true else 'wrong':10}{sum(row):>8} " + "".join(f"{v:>19}" for v in row))
    for true in (True, False):
        row = [sum(v for k, v in c.items() if k[1] == true and k[2] == s) for s in states]
        print(f"{'ALL':16}{'right' if true else 'wrong':10}{sum(row):>8} " + "".join(f"{v:>19}" for v in row))
    if len(sys.argv) > 3:
        for o in [x for g in got for x in g[1]][: int(sys.argv[3])]:
            print("\n----", o[0], "| truth:", o[2], "| said:", o[3], "|", o[1], "\n" + o[4])
