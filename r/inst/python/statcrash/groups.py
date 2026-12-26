"""Was one group picked out of many? "Up 30% in this region": what does the same table say about the other 49?"""

import math
import re
import unicodedata
from dataclasses import dataclass, field, replace

import numpy as np

from . import table as T
from .many import _part, split
from .reading import Claim, NotUnderstood, read_claim

TOTAL = re.compile(r"(?:the )?(?:grand |sub)?(?:totals?|all|overall|average|mean|national|everyone|everywhere|whole \w+|(?:national|overall) (?:total|average))|"
                   r"all (?:\w+ )?(?:groups|ages|people|persons|areas|regions|states|districts|countries|counties|cities|schools|causes|types)")
KIND = r"(?:region|district|city|county|council|state|province|territory|area|borough|municipality|parish|prefecture|canton)"


@dataclass
class Group:
    """How the group in the claim compares with the others in the table."""

    name: str
    word: str  # "region"
    words: str  # "regions"
    n: int = 1  # how many groups are compared, this one included
    rows: list = field(default_factory=list)  # (name, value at the start, value at the end, change), the largest in the direction of the claim first
    rank: int | None = None
    as_much: int | None = None  # how many others changed at least as much
    average: float | None = None  # the change of the average of all groups
    middle: tuple | None = None  # the middle half of the changes
    apart: float | None = None  # the change compared with the average of the others
    shared: float | None = None  # the part of the change that the average of the others shows too
    same: list | None = None  # for a record or a run: the other groups of which the same is true
    expected: float | None = None  # and how many there would be from ordinary ups and downs alone
    chance: float | None = None  # how often the group that stands out most strays this far when none differs for good
    answer: str | None = None  # "yes", "perhaps", "no", "shared", "too few" or None when there is only a comparison
    left_out: list = field(default_factory=list)  # (names, why)
    lines: dict = field(default_factory=dict, repr=False)  # the numbers of every group, for the chart


# --------------------------------------------------------------------------- the groups in a table
def _words(by):
    """What one group is called, and what several are called."""
    if not isinstance(by, str) or by.lower() == "columns":
        return "group", "groups"
    w = re.sub(r"(?<=[a-z])(?=[A-Z])|[_.\s]+", " ", by).strip()
    w = re.sub(r"\s+(?:names?|codes?|ids?|labels?)$", "", w, flags=re.I) or "group"
    w = w if w.isupper() and len(w) > 1 else w.lower()
    if re.search(r"(?:series|species)$", w):
        return w, w
    return w, w[:-1] + "ies" if re.search(r"[^aeiou]y$", w) else w + "es" if re.search(r"(?:s|x|ch|sh)$", w) else w + "s"


def _several(data):
    """Is this a dictionary with a series for every group?"""
    return isinstance(data, dict) and bool(data) and all(isinstance(v, dict) or hasattr(v, "index") and hasattr(v, "to_numpy") for v in data.values())


def parts(data, by, value, time):
    """{group: a table or series of its own}, and the name of the column with the numbers."""
    from .claims import _is_time

    if _several(data):
        if by is not None:
            raise ValueError("the data already hold one series for each group, so leave by= out")
        return {str(k): v for k, v in data.items()}, value, None
    if by is None:
        raise ValueError("group= needs by=, the name of the column that holds the groups")
    cols = T.names(data)
    if isinstance(by, str) and by in cols:
        rest = [k for k in cols if k != by]
        slim = data[rest] if hasattr(data, "columns") else {k: data[k] for k in rest}
        found = split(data, by)
        years = [k for k in rest if re.fullmatch(r"\s*[Xx]?(?:1[5-9]|20)\d\d(?: \[YR\d{4}\])?\s*", str(k))]
        if len(years) >= 2 and value is None and time is None:  # one row for each group, one column for each year
            many = [k for k, rows in found.items() if len(rows) > 1]
            if many:
                raise ValueError(f"this table has a column for every year, and {many[0]!r} has more than one row. Keep one row for each {_words(by)[0]}")
            return {k: {int(re.search(r"\d{4}", str(y))[0]): np.asarray(slim[y]).tolist()[rows[0]] for y in years} for k, rows in found.items()}, None, None
        return {k: _part(slim, rows) for k, rows in found.items()}, value, time
    if by == "columns" or not isinstance(by, str):  # one column for each group
        if time is None:
            found = [k for k in cols if (by == "columns" or k not in by) and _is_time(k, T.column(data, k))]
            if len(found) > 1:
                raise ValueError(f"which column holds the time? Name it, for example time={found[0]!r}")
            time = found[0] if found else None
        if time is None and not hasattr(data, "index"):
            raise ValueError("which column holds the time? Name it, for example time='year'")
        when = T.column(data, time) if time is not None else np.asarray(data.index.to_timestamp() if hasattr(data.index, "to_timestamp") else data.index)
        names = [k for k in cols if k != time] if by == "columns" else list(by)
        for k in names:
            if k not in cols:
                raise ValueError(f"no column called {k!r}; the table has {', '.join(map(str, cols))}")
        names = [k for k in names if by != "columns" or T.column(data, k).dtype.kind in "iuf"]
        return {str(k): {"time": when, str(k): T.column(data, k)} for k in names}, "", "time"
    raise ValueError(f"no column called {by!r}; the table has {', '.join(map(str, cols))}")


# --------------------------------------------------------------------------- the group in the sentence
def _plain(text):
    """Lower case without accents, and where every letter came from."""
    out, where = [], []
    for i, ch in enumerate(text):
        for x in unicodedata.normalize("NFKD", ch):
            if not unicodedata.combining(x):
                out.append("'" if x in "\u2019\u2018`" else x.lower())
                where.append(i)
    return "".join(out), where


def _pattern(name, word):
    p = "".join("'?" if x == "'" else "(?:&|and)" if x == "&" else r"[\s-]+" if x in " -" else re.escape(x) for x in re.sub(r"\s+", " ", _plain(name)[0].strip()))
    if re.fullmatch(r"[\d.,\s-]+|\w", name.strip()):  # "district 5" and "ward A", never a bare 5 or A
        p = rf"{re.escape(word.lower())}\s+(?:no\.?\s*)?{p}"
    return re.compile(rf"(?<!\w){p}(?!\w)")


def _short(name, word):
    """ "Otago" for "Otago Region", "City of Perth" or "Perth (C)"."""
    s = re.sub(r"\s*\([^)]*\)\s*$", "", name)
    s = re.sub(rf"^(?:the )?{KIND} of (?:the )?|\s+(?:{KIND}|{re.escape(word)})(?: council)?$", "", s, flags=re.I).strip()
    return s or name


def find(claim, names, word, words, group=None):
    """(the group that the claim is about, the sentence without its name)."""
    text, where = _plain(claim)

    def look(call):
        hits, left = {}, text
        for k in sorted(names, key=lambda k: -len(call(k))):
            m = [m for m in _pattern(call(k), word).finditer(left)
                 if len(call(k).strip()) > 2 or claim[where[m.start()]: where[m.end() - 1] + 1].endswith(call(k).strip())]
            for x in m:
                hits.setdefault(k, []).append(x.span())
                left = left[: x.start()] + "\0" * (x.end() - x.start()) + left[x.end():]
        return hits

    if group is not None:
        same = [k for k in names if k == str(group)] or [k for k in names if _plain(k)[0] == _plain(str(group))[0]]
        if len(same) != 1:
            raise ValueError(f"no {word} called {str(group)!r}. The table has {_some(names)}")
        names = same
    hits = look(lambda k: k) or look(lambda k: _short(k, word))
    if len(hits) > 1:
        raise NotUnderstood(f"the claim names more than one {word}: {', '.join(hits)}. Say which one it is about, for example group={next(iter(hits))!r}")
    if not hits:
        if group is None:
            raise NotUnderstood(f"the claim names none of the {len(names)} {words} in the table, which are {_some(names)}. Name the {word} with group=")
        return names[0], claim
    (name, spans), = hits.items()
    for a, b in sorted(spans, reverse=True):
        claim = claim[: where[a]] + "Somewhere" + claim[where[b - 1] + 1:]
    return name, claim


def _some(names, most=6):
    names = list(map(str, names))
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


# --------------------------------------------------------------------------- the comparison
def check_group(claim, data, value, time, by, group, how, per, said, seed):
    """check_claim for one group of a table with many."""
    from . import claims as C

    tables, value, time = parts(data, by, value, time)
    named = getattr(getattr(data, "columns", None), "name", None)  # what pandas calls the columns of a wide table
    word, words = _words(named if named and (by == "columns" or not isinstance(by, str)) else by)
    totals = [k for k in tables if TOTAL.fullmatch(_plain(k)[0].strip()) or _plain(k)[0].strip() == f"all {words.lower()}"]
    if isinstance(claim, Claim):
        if group is None:
            raise ValueError(f"name the {word} with group=")
        name, c = find("", list(tables), word, words, group)[0], claim
    else:
        name, hidden = find(claim, list(tables), word, words, group)
        try:
            c = read_claim(hidden)
        except NotUnderstood as e:
            raise NotUnderstood(f"I cannot read this claim with certainty: {str(e).replace('Somewhere', name)}.\n{C.EXAMPLES}") from None
        c = replace(c, text=claim.strip(), ignored=[x.replace("Somewhere", name) for x in c.ignored])
    column = {k: k for k in tables} if value == "" else dict.fromkeys(tables, value)
    rep = C.check_claim(c, tables[name], column[name], time, how=how, per=per, said=said, seed=seed)
    called = rep.series.name
    rep.series = replace(rep.series, name=name if called in ("the value", name) else f"{called} ({name})")
    if name in totals:
        rep.notes.append(f"The claim is about {name}, so it is not compared with single {words}.")
        return rep
    raw = {}
    for k, t in tables.items():
        _, years, months, v = C._columns(t, column[k], time)
        keep = C._known(said, years, months)
        raw[k] = (k, years[keep], months[keep], v[keep])
    rep.group = compare(rep, raw, name, totals, how, seed, word, words)
    return rep


def compare(rep, raw, name, totals, how, seed, word, words):
    from . import claims as C

    g = Group(name, word, words)
    c, s = rep.claim, rep.series
    if rep.values is None or rep.end is None or rep.number == C.CANNOT:
        return None
    keys = s.first + s.every * np.arange(len(s.y))
    grid = {}
    for k, (_, years, months, v) in raw.items():
        try:
            t = {"year": C._yearly, "quarter": C._quarterly, "month": C._monthly}[s.step](k, years, months, v, how)
        except ValueError:
            t = None
        t = C._rolled(t, s.roll, how) if t is not None and s.roll > 1 else t
        at = [None if t is None else t.at(int(q)) for q in keys]
        grid[k] = np.array([np.nan if i is None else t.y[i] for i in at])
    here = grid[name]
    grid = {k: y * (100.0 if s.y[rep.end] and abs(s.y[rep.end] / here[rep.end] - 100) < 1e-6 else 1.0) for k, y in grid.items()}  # 0.05 and 5%
    totals = [k for k in totals if k != name] or _hidden_totals(grid, name)
    if totals:
        g.left_out.append((totals, f"{'is' if len(totals) == 1 else 'are'} left out, because {'it covers' if len(totals) == 1 else 'they cover'} all the others"))
    grid = {k: y for k, y in grid.items() if k not in totals}
    e = rep.end
    if c.kind == "level":
        ok = {k: y[e] for k, y in grid.items() if np.isfinite(y[e])}
        _missing(g, grid, ok, s.label(e))
        g.n = len(ok)
        if g.n < 2:
            return None
        g.rows = sorted(((k, None, float(v), float(v)) for k, v in ok.items()), key=lambda r: -r[3])
        g.rank = 1 + sum(v > ok[name] for v in ok.values())
        g.average = float(np.mean(list(ok.values())))
        g.lines = {k: grid[k] for k in ok}
        return g
    if c.kind != "change":
        return _the_same(g, rep, raw, grid, how, seed)
    b = rep.start
    ok = {k: y for k, y in grid.items() if np.isfinite(y[b]) and np.isfinite(y[e])}
    _missing(g, grid, ok, f"{s.label(b)} or {s.label(e)}")
    g.n = len(ok)
    if g.n < 2:
        return None
    g.lines = ok
    d = c.direction or (1 if rep.values[1] >= rep.values[0] else -1)
    percent = _in_percent(rep)

    def change(a, z):
        return z - a if not percent else 100 * (z / a - 1) if a > 0 else math.nan

    g.rows = sorted(((k, float(y[b]), float(y[e]), float(change(y[b], y[e]))) for k, y in ok.items()), key=lambda r: -d * r[3] if r[3] == r[3] else math.inf)
    mine = change(ok[name][b], ok[name][e])
    seen = np.array([r[3] for r in g.rows if r[3] == r[3]])
    g.as_much = int(np.sum(d * seen >= d * mine)) - 1
    g.rank = 1 + int(np.sum(d * seen > d * mine))
    g.middle = tuple(float(q) for q in np.quantile(seen, [0.25, 0.75])) if len(seen) >= 8 else None
    every = np.array([(y[b], y[e]) for y in ok.values()])
    others = np.array([(y[b], y[e]) for k, y in ok.items() if k != name]).mean(axis=0)
    g.average = float(change(*every.mean(axis=0)))
    rest = change(*others)
    g.apart = float(mine - rest if not percent else 100 * ((1 + mine / 100) / (1 + rest / 100) - 1) if rest > -100 else math.nan)
    g.shared = float(rest / mine) if mine else None
    if rep.number == C.WRONG and d * mine <= 0:
        return g
    names = list(ok)
    picked = rep.start_year in ("decides", "helps") and c.start is not None
    g.chance = stands_out(np.array([ok[k] for k in names]), names.index(name), b, e, s, picked, seed)
    if g.shared is not None and g.shared >= 0.5:
        g.answer = "shared"
    elif g.chance is None:
        g.answer = "too few"
    else:
        g.answer = "yes" if g.chance <= C.RARE else "no" if g.chance > C.COMMON else "perhaps"
    return g


def _in_percent(rep):
    unit = rep.claim.unit
    if unit in ("points", "number"):
        return False
    if unit in ("percent", "times"):
        return True
    return not rep.claim.percent and np.nanmin(rep.series.y) > 0


def _missing(g, grid, ok, when):
    gone = [k for k in grid if k not in ok]
    if gone:
        g.left_out.append((gone, f"{'has' if len(gone) == 1 else 'have'} no number for {when}"))


def _hidden_totals(grid, name):
    """A group that is the sum or the average of all the others is the total, whatever its name."""
    if len(grid) < 4:
        return []
    names, Y = list(grid), np.array(list(grid.values()))
    full = np.isfinite(Y).all(axis=0)
    if full.sum() < 2:
        return []
    Y = Y[:, full]
    for j, k in enumerate(names):
        rest = np.delete(Y, j, axis=0)
        for x in (rest.sum(axis=0), rest.mean(axis=0)):
            if k != name and np.all(np.abs(Y[j] - x) <= 2e-3 * np.abs(x)) and np.any(x) and np.ptp(rest, axis=0).max() > 0:
                return [k]
    return []


def _the_same(g, rep, raw, grid, how, seed):
    """A record, a run or a first: of how many other groups could the same be said, and how many would there be by chance?"""
    from . import claims as C

    c = rep.claim
    d = c.direction or rep.record.get("direction") or 0
    keep_level = c.kind == "first"
    bare = replace(c, direction=d, amount=None, values=None, also=None, level=c.level if keep_level else None)
    g.same, counted = [], 0
    for k in grid:
        try:
            r = C._check(bare, raw[k], how, seed, quick=True)
        except ValueError:
            continue
        if r.number == C.CANNOT or r.series.label(r.end) != rep.series.label(rep.end):  # it has no number, or not for that date
            continue
        counted += 1
        if r.number == C.RIGHT and k != g.name:
            g.same.append(k)
    g.n = counted
    _missing(g, {k: 0 for k in grid}, {k: 0 for k in grid if np.isfinite(grid[k][rep.end])}, rep.series.label(rep.end))
    if g.n < 2:
        return None
    if rep.number == C.WRONG or c.kind == "flat":
        return g
    if g.same and len(g.same) >= 0.25 * (g.n - 1):
        g.answer = "shared"
    if rep.chance is not None:
        g.expected = 0.5 * rep.chance * g.n  # the chance counts records up and down
        g.answer = g.answer or ("yes" if g.expected <= C.RARE else "no" if g.expected > C.COMMON else "perhaps")
    elif rep.ups_and_downs == "too few":
        g.answer = g.answer or "too few"
    return g


def stands_out(Y, g, b, e, s, picked, seed, most=60):
    """In made-up tables in which no group moves away from the others for good: how often does the one that stands out most stray as far as this one?

    Every group is measured against the average of the others, and by its own ups and downs, because small groups jump about more. What kind of
    ups and downs a group has is learned from the group itself and from all the others: groups of one table are often alike.
    """
    from . import claims as C

    rng = np.random.default_rng([seed, 11])
    low = np.nanmin(Y)
    if low >= 0:
        L = np.log(Y + (0 if low > 0 else 0.5 * np.nanmin(np.where(Y > 0, Y, np.nan))))
    else:
        L = Y.astype(float)
    begins = np.array([np.flatnonzero(np.isfinite(x))[0] for x in L])
    t0 = max(int(np.quantile(begins, 0.9, method="lower")), int(begins[g]))
    L, b, e = L[:, t0:], b - t0, e - t0
    L = np.where((begins <= t0)[:, None], L, np.nan)
    with np.errstate(all="ignore"):
        L = L - C._mean(L)[:, None]
        total, n = np.nansum(L, axis=0), np.isfinite(L).sum(axis=0)
        D = np.array([x - (total - np.nan_to_num(x)) / (n - np.isfinite(x)) for x in L])
    if s.step != "year" and s.every == 1 and s.roll == 1:
        first = s.first + t0
        for j, x in enumerate(D):
            season = C._season(x, first, C.PER[s.step]) if np.isfinite(x).any() else None
            if season is not None:
                D[j] = x - season[(first + np.arange(len(x))) % len(season)]
    size, alike = C._steps(D)
    line = e - b >= 5
    fine = [j for j in range(len(D)) if np.isfinite(np.diff(D[j])).sum() >= 5 and size[j] > 1e-9 and np.isfinite(alike[j]) and np.isfinite(D[j][[b, e]]).all()
            and (not line or np.isfinite(D[j][b: e + 1]).sum() >= 5)]
    if g not in fine:
        return None
    others = [j for j in fine if j != g]
    if len(others) > most:
        others = sorted(rng.choice(others, most, replace=False).tolist())
    if len(Y) == 2:  # the difference between two is the same for both
        others = []
    use = [g] + others
    many = sum(map(len, C.KINDS.values()))
    runs = int(np.clip(1e7 / (many * len(use) * (D.shape[1] + 30)), 120, 2000))
    like, tail = np.zeros((many, len(use))), np.zeros((many, len(use)))
    seen = None
    for col, j in enumerate(use):
        x, ok = D[j], np.isfinite(D[j])

        def far(stack, w, starts):
            if line:
                return np.abs(np.where(ok, stack, 0) @ w)
            return np.abs(stack[:, [e]] - stack[:, starts])

        w = C._slopes(ok, [(b, e)]) if line else None
        z = float(far(x[None], w, [b])[0, 0] / size[j])
        seen = z if col == 0 else seen
        spread = math.log(max(C._spread(x, ok), 1e-12))
        if picked and line:
            starts = [i for i in np.unique(np.linspace(0, e - 5, 40).astype(int)).tolist() if ok[i: e + 1].sum() >= 5]
            pw, ps = C._slopes(ok, [(b, e)] + [(i, e) for i in starts]), None
        elif picked:
            pw, ps = None, [i for i in range(e) if ok[i]]
        for kind, (_, m) in enumerate(C._made_up(x, runs, rng)):
            m[:, ~ok] = np.nan
            step, r = C._steps(m)
            near = np.exp(-0.5 * (((r - alike[j]) / (0.5 / math.sqrt(ok.sum()))) ** 2 + ((np.log(C._spread(m, ok)) - spread) / 0.1) ** 2)) + 1e-9
            moved = far(m, w, [b])[:, 0] / step
            like[kind, col] = near.mean()
            if col:  # how far the others went tells how far such groups go
                scale = math.sqrt(float(np.mean(moved * moved)))
                like[kind, col] *= (1 + (z / scale) ** 2 / 3) ** -2 / scale
            if picked:
                moved = far(m, pw, ps).max(axis=1) / step
            tail[kind, col] = float((near * (moved >= seen * (1 - 1e-12))).sum() / near.sum())
    kinds = like.sum(axis=1) > 0
    like, tail = like[kinds] / like[kinds].max(axis=0), tail[kinds]
    share = np.full(len(like), 1 / len(like))
    for _ in range(60):  # how common each kind is among the groups, and which kind each group is
        w = share[:, None] * like
        w = w / w.sum(axis=0)
        share = w.sum(axis=1) + 1 / len(like)
        share = share / share.sum()
    w = share[:, None] * like
    p = np.minimum((w / w.sum(axis=0) * tail).sum(axis=0), 1 - 1e-9)
    stand = np.full(len(use), (len(Y) - 1) / max(1, len(use) - 1))  # when only some were made up, each one stands for several
    stand[0] = 1
    return float(1 - np.exp((stand * np.log1p(-p)).sum()))


__all__ = ["Group", "check_group", "stands_out"]
