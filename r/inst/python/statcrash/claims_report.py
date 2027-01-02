"""The report of ``check_claim`` in plain words. It is about the claim, never about the person who made it."""

from __future__ import annotations

import math

import numpy as np

from .reading import MONTHS
from .report import _grid, _wrapped


def _cap(name):
    """The name at the start of a sentence."""
    first = name.split(" (")[0]  # "income (Ohio)"
    return name[:1].upper() + name[1:] if first.replace(" ", "").isalpha() and first.islower() else name


def _n(v, like=None, sig=4):
    """A number with as many digits as a reader needs: about four, or enough to see the difference with ``like``."""
    if v is None or not math.isfinite(v):
        return "?"
    big = abs(v) if v else 1.0
    digits = sig - 1 - math.floor(math.log10(big))
    if like is not None and like != v and math.isfinite(like):
        digits = max(digits - 1, 1 - math.floor(math.log10(abs(like - v))))
    digits = int(np.clip(digits, 0, 10))
    s = f"{v:,.{digits}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def _p(v):
    """A percentage."""
    a = abs(v)
    return f"{v:,.0f}%" if a >= 10 else f"{v:.1f}%" if a >= 0.95 else f"{v:.2g}%"


def _often(v):
    return "more than 99%" if v > 0.99 else "less than 1%" if v < 0.01 else f"{100 * v:.0f}%"


def _change(v, unit):
    """A signed change in words: "up 30%"."""
    if v is None or not math.isfinite(v):
        return "cannot be given in percent"
    word = "up" if v > 0 else "down" if v < 0 else "no change"
    if v == 0:
        return word
    return f"{word} {_p(abs(v))}" if unit == "percent" else f"{word} {_n(abs(v), sig=3)}" + (" points" if unit == "points" else "")


def _unit(rep):
    c = rep.claim
    if c.unit in ("percent", "times"):
        return "percent"
    if c.unit == "points" or c.unit is None and c.percent:
        return "points"
    if c.unit == "number":
        return "number"
    return "percent" if np.nanmin(rep.series.y) > 0 else "number"


def _way(rep):
    c = rep.claim
    return c.direction or rep.record.get("direction") or (1 if rep.values and rep.values[0] is not None and rep.values[1] >= rep.values[0] else -1)


def _when(rep):
    s = rep.series
    a, b = (s.label(i) if i is not None else None for i in (rep.start, rep.end))
    return a, b


def _to(c):
    """ "more than 12" for the end value of a claim."""
    return {"least": "more than ", "most": "less than ", "near": "almost ", "about": "about "}.get(c.end_bound, "") + _n(c.values[1])


def _named(w):
    """What to call the last one in the table: "June", "third quarter"."""
    return MONTHS[w.month - 1].capitalize() if w.span == 1 else str(w)[4:] if str(w).endswith("quarter") else "such period"


def _each(c):
    """ "a year" or "in 10 years" of a claim about a rate."""
    return "" if not c.every else " a decade" if c.every == (10, "year") else f" a {c.every[1]}" if c.every[0] == 1 else f" in {c.every[0]} {c.every[1]}s"


def _said_amount(c):
    bound = {"least": "more than ", "most": "at most ", "near": "almost ", "about": "about "}.get(c.bound, "")
    if c.unit == "percent":
        return f"{bound}{c.amount:.3g}%"
    if c.unit == "points":
        return f"{bound}{c.amount:g} points"
    if c.unit == "times":
        return f"{bound}{c.amount:g} times"
    return f"{bound}{_n(c.amount)}"


def _reading(rep):
    """How the sentence was understood."""
    c, s = rep.claim, rep.series
    a, b = _when(rep)
    a = a or (str(c.start) if c.start not in (None, "first") else "the start of the table" if c.start == "first" else
              f"{c.back[0]} {c.back[1]}{'s' if c.back[0] != 1 else ''} earlier" if c.back else "?")
    b = b or (str(c.end) if c.end else "the end of the table")
    newest = f", the last {s.step} in the table" if c.end is None and rep.end is not None else (
        f", the last {_named(c.end)} in the table" if "last" in rep.record else "")
    if c.kind == "record" and c.of == "change" or c.kind == "first":
        way = {1: "rise", -1: "fall", 0: "change"}[c.direction]
        since = ("of the whole table" if c.start == "first" else f"since {c.start}" if c.start else
                 f"in {c.back[0]} {c.back[1]}s" if c.back[0] != 1 else f"in the last {c.back[1]}") if c.start or c.back else ""
        size = f", by {_said_amount(c)}" if c.amount is not None else ""
        size += f", to {_to(c)}" if c.values and c.values[1] is not None else ""
        before = r["before"] if "before" in (r := rep.record) else "one step earlier"
        if c.kind == "first" and c.level is not None:
            return f"{s.name} is {'at or above' if c.direction > 0 else 'at or below'} {_n(c.level)} in {b}{newest}, for the first time {since}"
        if c.kind == "first":
            return f"{s.name} {'rose' if c.direction > 0 else 'fell'} from {before} to {b}{newest}{size}: the first {way} {since}"
        return f"the change of {s.name} from {before} to {b}{newest}{size}{',' if newest or size else ''} is the {'smallest' if c.gentle else 'biggest'} {way} {since}"
    if c.kind == "level":
        bound = {"least": "at least ", "most": "at most ", "near": "almost ", "about": "about "}.get(c.bound, "")
        return f"{s.name} was {bound}{_n(c.level)} in {b}{newest}"
    if c.kind == "flat":
        what = {1: "has not risen", -1: "has not fallen", 0: "has not changed"}[c.direction]
        return f"{s.name} {what} from {a} to {b}{newest}" + (f", at {_n(c.level)}" if c.level is not None else "")
    if c.kind == "record":
        what = {1: "the highest", -1: "the lowest", 0: "a record"}[c.direction]
        level = f", at {_n(c.level)}" if c.level is not None else ""
        since = "of the whole table" if c.start == "first" else f"since {c.start}" if c.start else f"in {c.back[0]} {c.back[1]}s"
        since += f", among the same {s.step}s of every year" if c.same_month else ""
        return f"{s.name} in {b}{newest.replace(', ', ' (') + ')' if newest else ''} is {what} {since}{level}"
    if c.kind == "run":
        return f"{s.name} {'rose' if _way(rep) > 0 else 'fell'} every {s.word} from {a} to {b}{newest}"
    way = "rose" if _way(rep) > 0 else "fell"
    if c.unit == "times":
        size = f" to {_said_amount(c)} as much" if c.direction > 0 else f" by a factor of {_said_amount(c)}"
    else:
        size = f" by {_said_amount(c)}{_each(c)}" if c.amount is not None else ""
        size += f" ({_n(c.also[0])}{'%' if c.also[1] == 'percent' else ''})" if c.also else ""
    if c.values:
        size += (f" from {_n(c.values[0])}" if c.values[0] is not None else "") + (f" to {_to(c)}" if c.values[1] is not None else "")
    return f"{s.name} {way}{size} between {a} and {b}{newest}"


def _facts(rep):
    """What the table says, always with the numbers themselves."""
    s, (x, z) = rep.series, rep.values
    a, b = _when(rep)
    if x is None:
        return f"{_cap(s.name)} was {_n(z)} in {b}."
    diff = z - x
    text = f"{_cap(s.name)} went from {_n(x, z)} in {a} to {_n(z, x)} in {b}"
    if diff == 0:
        return text + ": no change."
    if _unit(rep) == "points":
        return text + f": {_change(diff, 'points')}."
    text += f": {'up' if diff > 0 else 'down'} {_n(abs(diff), sig=3)}"
    if np.nanmin(s.y) > 0:
        text += f", or {_p(100 * abs(z / x - 1))}"
        ratio = max(z / x, x / z)
        if rep.claim.unit == "times" or ratio >= 3:
            text += f" ({ratio:.3g} times {'as much' if diff > 0 else 'less'})" if diff > 0 else f" (a factor of {ratio:.3g})"
    return text + "."


ANSWER = {"right": "Yes", "nearly right": "Nearly", "wrong": "No", "cannot be checked": "Cannot be checked"}


def _one(rep):
    c, s, r = rep.claim, rep.series, rep.record
    a, b = _when(rep)
    out = []
    if c.kind == "first" or c.kind == "record" and c.of == "change":
        out += _changes(rep)
    elif c.kind == "record":
        d, (year, best) = r["direction"], r["best"]
        most, more = ("highest", "higher") if d > 0 else ("lowest", "lower")
        z = rep.values[1]
        if r["rank"] == 1:
            last = f" The last {s.word} that was {more} is {r['since']}." if r["since"] else f" No earlier {s.word} in the table was {more}."
            gap = abs(z - best)
            tie = " That is a tie." if gap == 0 else f" That is {_n(gap)} {'above' if d > 0 else 'below'} the next one, {_n(best, z)} in {year}."
            if 0 < gap < 0.25 * r["size"]:
                tie += f" The lead is small: {s.name} usually moves by {_n(r['size'], sig=2)} from one {s.word} to the next."
            out.append(f"{_cap(s.name)} was {_n(z, best)} in {b}, the {most} of {r['n'] + 1} {s.word}s.{tie}{last}")
        else:
            out.append(f"{_cap(s.name)} was {_n(z, best)} in {b}. {r['rank'] - 1} of the {r['n']} {s.word}s before it {'was' if r['rank'] == 2 else 'were'} {more}, "
                       f"with {_n(best, z)} in {year} as the {most}.")
        if c.level is not None and rep.number != "right":
            out.append(f"The claim gives {_n(c.level)}.")
    elif c.kind == "run":
        word = "rises" if r["direction"] > 0 else "falls"
        if rep.number == "right":
            out.append(f"All {rep.end - rep.start} steps from {a} to {b} were {word}." + (f" The run is longer still: {r['run']} in a row." if r["run"] > rep.end - rep.start else ""))
        else:
            many = r["breaks"]
            out.append(f"Not every step from {a} to {b} was a {word[:-1]}: not in {', '.join(many[:6])}{' and others' if len(many) > 6 else ''}. "
                       + (f"The run up to {b} is {r['run']} long." if r["run"] else f"{b} itself was not."))
        out.append(_facts(rep))
    elif c.kind == "flat":
        out.append(_facts(rep))
        moved = abs(rep.values[1] - rep.values[0])
        if r["size"] > 0:
            out.append(f"{_cap(s.name)} usually moves by {_n(r['size'], sig=2)} from one {s.word} to the next, so this is "
                   + ("about nothing." if moved <= 0.25 * r["size"] else "less than one ordinary step." if moved <= r["size"] else
                      f"{moved / r['size']:.1f} ordinary steps."))
    else:
        out.append(_facts(rep))
        if rep.rate:
            q, unit = rep.rate, _unit(rep)
            d = _way(rep)
            text = f"That is {_change(d * q['ends'], unit)}{_each(c)} from the first to the last value"
            out.append(text + (f", and {_change(d * q['line'], unit)}{_each(c)} along a straight line through all {s.word}s." if q["line"] is not None else "."))
        out += [x + "." for x in rep.instead]
    if rep.claim.open and rep.values[0] is not None:
        out.append(_compared_with(rep))
    if rep.adjusted:
        label, change, other = rep.adjusted
        out.append(f"{label} went {_change(other, 'percent')} in the same time. Divided by {label}, {s.name} went {_change(change, 'percent')}.")
    if rep.season is not None and rep.values[0] is not None and rep.series.every == 1:
        share = rep.season
        if abs(share) > 0.25 * abs(rep.values[1] - rep.values[0]) and share * (rep.values[1] - rep.values[0]) > 0:
            out.append(f"These are different months. About {_n(abs(share), sig=2)} of the change is there every year between {a.split()[0]} and {b.split()[0]}, "
                       "so compare the same month of both years.")
    return out


def _compared_with(rep):
    """The claim does not say what it compares with: name both ways."""
    s, (a, b) = rep.series, _when(rep)
    text = f"The claim does not say what {b} is compared with. This uses {a}"
    for _, state, values, label in rep.other:
        if label == a or values[0] is None:
            continue
        unit = _unit(rep) if values[0] > 0 or _unit(rep) == "points" else "number"
        change = 100 * (values[1] / values[0] - 1) if unit == "percent" else values[1] - values[0]
        fits = {"right": "fits too" if rep.number == "right" else "fits better"}.get(state, "does not fit" if rep.number == "right" else "does not fit either" if rep.number == "wrong" else "fits less well")
        text += f". Compared with {label}, {s.name} is {_change(change, unit).replace('no change', 'the same')}, which {fits}"
        break
    return text + "."


def _changes(rep):
    """The last change against the ones before it."""
    c, s, r = rep.claim, rep.series, rep.record
    a, b = _when(rep)
    d = r["direction"]
    way, ways = ("rise", "rises") if d > 0 else ("fall", "falls")
    if c.kind == "first" and c.level is not None:
        side = "at or above" if d > 0 else "at or below"
        short = "just short of" if rep.number == "nearly right" else f"which is not {side}"
        out = [f"{_cap(s.name)} was {_n(rep.values[1], c.level)} in {b}, {side if r['now'] else short} {_n(c.level)}."]
        if r["others"]:
            out.append(f"It was {side} that level before, last in {r['others'][-1]}.")
        elif r["now"]:
            out.append(f"The last time before that was {r['since']}." if r["since"] else "It never was before in this table.")
        return out
    x, z = rep.values
    points = _unit(rep) == "points"
    text = f"{_cap(s.name)} went from {_n(x, z)} in {r['before']} to {_n(z, x)} in {b}: {_change(z - x, 'points' if points else 'number')}"
    out = [text + (f", or {_p(100 * abs(z / x - 1))}." if x > 0 and z != x and not points else ".")]
    if c.kind == "first":
        if r["others"]:
            many = len(r["others"])
            out.append(f"It is not the first {way}: there {'was one' if many == 1 else f'were {many}'} before it in that time, last in {r['others'][-1]}.")
        elif r["now"]:
            out.append(f"The last {way} before it was in {r['since']}." if r["since"] else f"The table has no earlier {way}.")
        return out
    top = "smallest" if c.gentle else "biggest"
    for k, f in r["found"].items():
        words = "In percent, it" if k == "percent" else "In numbers, it" if len(r["found"]) > 1 else "It"
        unit = k
        if d * f["now"] <= 0:
            out.append(f"It is not a {way} at all.")
            break
        if r["tops"][k] and d * f["best"][1] <= 0:
            out.append(f"It is the only {way} in that time.")
            break
        if r["tops"][k]:
            out.append(f"{words} is the {top} {way} in that time. Next comes {_change(f['best'][1], unit)} in {f['best'][0]}.")
        else:
            out.append(f"{words} is number {f['rank']} of {f['n'] + 1}. The {top} is {_change(f['best'][1], unit)} in {f['best'][0]}.")
    return out


START = {"decides": "Yes, the start decides it", "helps": "Partly", "hurts": "Yes, but another start would make it larger", "fits": "No"}


def _two(rep):
    s, unit, d = rep.series, _unit(rep), _way(rep)
    a, b = _when(rep)
    out = []
    now = next((x[2] for x in rep.others if x[0] == a), None)
    if rep.claim.kind == "flat":
        up, n = rep.record.get("moved", (0, 0))
        word = "higher" if d > 0 else "lower"
        if n:
            out.append(f"{b} is {word} than {up} of the other {n} {s.word}s before it.")
        near = [x for x in rep.others if x[0] != a and abs(int(x[0].split()[-1]) - int(a.split()[-1])) <= 3]
        if near and rep.start_year != "fits":
            out.append(f"From the {s.word}s next to {a}, the same comparison gives " + ", ".join(f"{_change(x[2], unit)} ({x[0]})" for x in near) + ".")
        return out
    if rep.around is not None:
        lo, hi = rep.record["around"]
        side = {"decides": f"{a} was {'low' if d > 0 else 'high'} for its time. ", "helps": f"{a} was {'low' if d > 0 else 'high'} for its time. ",
                "hurts": f"{a} was {'high' if d > 0 else 'low'} for its time. ", "fits": ""}[rep.start_year]
        same = _change(d * rep.around, unit) == _change(now, unit)
        if rep.season is not None:
            out.append("The two sentences below leave out what every year shows.")
            same = False
            now = None
        out.append(f"{side}Counted from the average of {lo} to {hi}, the change is {_change(d * rep.around, unit)}{', the same' if same else f' instead of {_change(now, unit)}' if now is not None else ''}.")
    elif rep.others:
        out.append(f"{a} has too few {s.word}s around it in the table to tell whether it was unusual.")
    if rep.line is not None:
        out.append(f"A straight line through all {s.word}s from {a} to {b} goes {_change(d * rep.line, unit)}.")
    if "earlier" in rep.record:
        label, v = rep.record["earlier"]
        if now is not None and math.isfinite(v) and not 2 / 3 < v / now < 1.5:
            out.append(f"The end matters too: up to {label}, one {s.word} earlier, it is {_change(v, unit)}.")
    rest = [x for x in rep.others if x[0] != a and math.isfinite(x[2])]
    other = [x for x in rest if x[2] * d <= 0]
    if rest:
        out.append(f"{len(other)} of the {len(rest)} other start {s.word}s {'gives' if len(other) == 1 else 'give'} no {'rise' if d > 0 else 'fall'} at all." if other else
                   f"Every other start {s.word} gives a {'rise' if d > 0 else 'fall'} too.")
    return out


def _table(rep, most=9):
    """The same change from other years: the ones next to it, and some spread over the rest."""
    a = rep.series.label(rep.start)
    rows = rep.others
    if len(rows) > most:
        here = next(i for i, x in enumerate(rows) if x[0] == a)
        near = [i for i in range(here - 2, here + 3) if 0 <= i < len(rows)]
        far = np.linspace(0, len(rows) - 1, most - len(near)).round().astype(int).tolist()
        rows = [rows[i] for i in sorted(set(near + far))]
    unit = _unit(rep)
    return _grid(["start", rep.series.name, f"change to {rep.series.label(rep.end)}"],
                 [(x[0] + (" <- the claim" if x[0] == a else ""), _n(x[1]), _change(x[2], unit)) for x in rows])


LUCK = {"more": "Not likely", "unless picked": "Not likely, unless the start was picked", "unclear": "Perhaps", "ordinary": "Yes, easily", "too few": "Too few years to tell"}


def _three(rep):
    c, s = rep.claim, rep.series
    a, b = _when(rep)
    if rep.ups_and_downs == "too few":
        return [f"At least six {s.word}s in a row are needed for this."]
    out = []
    if c.kind == "flat":
        way = "rise" if rep.record["direction"] > 0 else "fall"
        out.append(f"Before {a}, {s.name} went {_change(rep.record['slope'], 'number')} a {s.word}. Had that gone on, ordinary ups and downs would still show "
                   f"a stretch like this from {a} to {b} in {_often(rep.chance)} of cases, and from some start up to {a} in {_often(rep.picked)}.")
        out.append({"ordinary": f"So this stretch does not show that the earlier {way} stopped.", "unclear": f"So it cannot be told whether the earlier {way} stopped."}
                   .get(rep.ups_and_downs, f"So the earlier {way} did stop or slow down."))
        return out
    if "usual" in rep.record:
        m, n = rep.record["usual"]
        out.append(f"{'None' if m == 0 else m} of the {n} earlier changes from one {s.word} to the next in the table {'was' if m == 1 else 'were'} this large, up or down.")
    stands = rep.start_year in ("decides", "helps")
    made = "In made-up series that move like this one but have no lasting change, "
    p = rep.chance if rep.line_chance is None else rep.line_chance
    if c.kind == "record" and c.of == "change":
        out.append(f"{made}the last change is a record like this, up or down, in {_often(rep.chance)} of cases.")
    elif c.kind == "first":
        out.append(f"{made}the last change is the first one of its kind in as long a time, up or down, in {_often(rep.chance)} of cases.")
    elif c.kind == "record":
        out.append(f"{made}the last {s.word} is a record like this, high or low, in {_often(rep.chance)} of cases.")
    elif c.kind == "run":
        out.append(f"{made}these {s.word}s are a run like this, up or down, in {_often(rep.chance)} of cases.")
    else:
        out.append(f"{made}two {s.word}s this far apart differ this much, up or down, in {_often(rep.chance)} of cases.")
        if rep.one_sided is not None:
            out.append(f"Only a {'rise' if c.direction > 0 else 'fall'} this large: {_often(rep.one_sided)} of cases. The answer counts both ways, because the direction can be picked after the fact.")
    if rep.line_chance is not None:
        out.append(f"All {s.word}s from {a} to {b} together tell more than two of them: a line as steep as theirs appears in "
                   f"{_often(rep.line_chance)} of cases.")
    if rep.picked is not None and (rep.picked > 1.3 * p or stands):
        out.append(f"With a {'start' if c.end is None else 'start and end'} picked to suit the claim, that is {_often(rep.picked)}."
                   + (f" {a} stands out from the {s.word}s around it, so this is the number to look at." if stands else ""))
    return out


STANDS = {"shared": "No, others show much the same", "yes": "Yes", "perhaps": "Perhaps", "no": "Not clearly", "too few": "Too few years to tell"}


def _part_of(names, most=6):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _apart(rep):
    """The part of the result that is about the other groups: (words against the claim, words for it)."""
    g = rep.group
    if g is None or g.answer is None:
        return None, None
    if g.n == 2 and g.average is not None:
        other, _, _, change = next(r for r in g.rows if r[0] != g.name)
        if g.answer == "shared":
            return f"much of it is not special to {g.name}: {other} {_went(change, _unit(rep))}", None
        return (f"ordinary ups and downs easily give such a difference from {other}", None) if g.answer == "no" else (
            None, f"It is different for {other}" if g.answer == "yes" else None)
    if g.answer == "shared":
        return (f"much of it is not special to {g.name}: the average of all {g.n} {g.words} {_went(g.average, _unit(rep))}" if g.average is not None else
                f"the same is true of {len(g.same)} of the {g.n - 1} other {g.words}" if g.n > 2 else f"the same is true of {g.same[0]}"), None
    if g.answer == "no" and g.same:
        return f"the same is true of {len(g.same)} of the {g.n - 1} other {g.words}" if g.n > 2 else f"the same is true of {g.same[0]}", None
    if g.answer == "no":
        return f"with {g.n} {g.words} to choose from, ordinary ups and downs easily give one like this", None
    return None, f"It stands out among the {g.n} {g.words}" if g.answer == "yes" else None


def _went(v, unit):
    """ "went up 4%", or "did not change"."""
    text = _change(v, unit)
    return f"went {text}" if text.startswith(("up", "down")) else "did not change"


def _group(rep):
    """One group among the others: the comparison, how often one of so many strays this far, and a table."""
    g, c, unit = rep.group, rep.claim, _unit(rep)
    a, b = _when(rep)
    out, table = [], []
    if c.kind == "level":
        out.append(f"{g.name} is number {g.rank} of {g.n} from the top. The average of all {g.n} {g.words} is {_n(g.average)}.")
        rows = [(k, _n(v)) for k, _, v, _ in g.rows]
        table = _grid([g.word, b], _choose(rows, g.name))
    elif c.kind != "change":
        if g.same:
            out.append(f"The same is true of {len(g.same)} of the {g.n - 1} other {g.words}: {_part_of(g.same)}." if g.n > 2 else f"The same is true of {g.same[0]}.")
        else:
            out.append(f"It is true of none of the {g.n - 1} other {g.words}." if g.n > 2 else f"It is not true of the other {g.word}.")
        if g.expected is not None:
            few = "less than one" if g.expected < 0.95 else f"about {g.expected:.0f}"
            out.append(f"If nothing lasting happens anywhere, ordinary ups and downs give {few} of {g.n} {g.words} one like this"
                       + (f", in {_often(1 - math.exp(-g.expected))} of cases at least one" if g.expected < 0.95 else " at any time") + ".")
    else:
        d = _way(rep)
        way = "rise" if d > 0 else "fall"
        mine = next(r[3] for r in g.rows if r[0] == g.name)
        if g.n == 2:
            other = next(r for r in g.rows if r[0] != g.name)
            out.append(f"{_cap(g.name)} {_went(mine, unit)}, and {other[0]} {_went(other[3], unit)}." if math.isfinite(other[3]) else f"{_cap(other[0])} went from zero to {_n(other[2])}.")
        elif d * mine > 0:
            out.append(f"This is the largest {way} of all {g.n} {g.words}." if g.rank == 1 else f"This {way} is number {g.rank} of the {g.n} {g.words}.")
        if g.n > 2:
            out.append(f"The average of all {g.n} {g.words} {_went(g.average, unit)}."
                       + (f" The middle half of them went from {_change(g.middle[0], unit)} to {_change(g.middle[1], unit)}." if g.middle else ""))
        if math.isfinite(g.apart) and g.n > 2:
            out.append(f"Compared with the average of the others, {g.name} {_went(g.apart, unit)}.")
        if g.chance is not None and not (g.answer == "shared" and g.chance > 0.2):
            if g.n > 2:
                out.append(f"In made-up tables in which no {g.word} moves away from the others for good, the one that stands out most strays this far in "
                           f"{_often(g.chance)} of cases. Each {g.word} is measured by its own ups and downs, because some jump about more than others.")
            else:
                out.append(f"In made-up tables in which the two do not move apart for good, they differ this much in {_often(g.chance)} of cases.")
        rows = [(k, _n(x, z), _n(z, x), _change(v, unit) if math.isfinite(v) else "?") for k, x, z, v in g.rows]
        table = _grid([g.word, a, b, "change"], _choose(rows, g.name))
    out += [f"{_part_of(names)} {why}." for names, why in g.left_out]
    return out, table


def _choose(rows, name, most=9):
    """The first rows, the last ones, and those around the claim."""
    here = next(i for i, r in enumerate(rows) if r[0] == name)
    n = len(rows)
    keep = set(range(n)) if n <= most else {0, 1, 2, here - 1, here, here + 1, n // 2, n - 2, n - 1} & set(range(n))
    return [(f"{i + 1}. {r[0]}" + (" <- the claim" if i == here else ""), *r[1:]) for i, r in enumerate(rows) if i in keep]


def _because(rep):
    """Why a claim about a record, a run, a first time or no change is wrong, in a few words."""
    c, s, r = rep.claim, rep.series, rep.record
    a, b = _when(rep)
    d = r.get("direction") or 1
    way = "rise" if d > 0 else "fall"
    z = rep.values[1]
    if c.kind == "record" and c.of == "value":
        most, more = ("highest", "higher") if d > 0 else ("lowest", "lower")
        year, best = r["best"]
        return f"{s.name} was {more} in {year}, at {_n(best, z)}" if r["rank"] > 1 else f"it is the {most}, but at {_n(z)}"
    if c.kind == "run":
        return f"{s.name} did not {way} in {r['breaks'][-1]}" if r["breaks"] else None
    if c.kind == "flat":
        moved = _change(rep.actual * d if c.unit != "times" else z - rep.values[0], _unit(rep) if c.unit != "times" else "number")
        return f"{s.name} went {moved}" if rep.values[0] != z else f"{s.name} was {_n(z)} in {b}"
    if c.kind == "first" and c.level is not None:
        side = "at or above" if d > 0 else "at or below"
        if not r["now"]:
            return f"{s.name} was {_n(z, c.level)} in {b}"
        return f"{s.name} was {side} {_n(c.level)} before, last in {r['others'][-1]}" if r["others"] else f"{s.name} was {_n(z)} in {b}"
    if c.kind == "first" and r["others"]:
        return f"there was a {way} before, in {r['others'][-1]}"
    if d * (z - rep.values[0]) <= 0:
        return f"{s.name} did not {way} in {b}"
    if c.kind == "record" and not any(r["tops"].values()):
        year, best = r["found"][r["unit"]]["best"]
        return f"the {way} in {year} was {'smaller' if c.gentle else 'bigger'}"
    x = rep.values[0]
    if c.amount is None:
        return f"{s.name} went from {_n(x, z)} to {_n(z, x)}"
    unit = _unit(rep) if x > 0 else "number"
    gives = _change(100 * (z / x - 1) if unit == "percent" else z - x, unit)
    return f"the table gives {gives.replace('up ', 'a rise of ').replace('down ', 'a fall of ')}"


def _result(rep):
    c, s = rep.claim, rep.series
    if rep.number == "cannot be checked":
        return f"This claim cannot be checked with this table: {rep.why or 'the numbers do not allow it'}."
    if c.kind == "level":
        return {"right": "The number is right.", "nearly right": "The number is nearly right.",
                "wrong": f"The number is not right: the table has {_n(rep.values[1], c.level)} in {_when(rep)[1]}."}[rep.number]
    a, b = _when(rep)
    thing = {"record": "record", "run": "run", "flat": "claim", "first": "claim"}.get(c.kind, "number")
    first = {"right": f"The {thing} is right", "nearly right": f"The {thing} is nearly right", "wrong": f"The {thing} is not right"}[rep.number]
    if rep.number == "wrong":
        if c.kind != "change":
            because = _because(rep)
            return f"{first}: {because}." if because else first + "."
        x, z = rep.values
        d = _way(rep)
        if d * (z - x) <= 0:
            return f"{first}: {s.name} {'did not change' if z == x else 'fell' if z < x else 'rose'}."
        if rep.rate:
            gives = _change(d * rep.actual, _unit(rep)).replace("up ", "a rise of ").replace("down ", "a fall of ")
            return f"{first}: the table gives {gives}{_each(c)}."
        gives = _change(100 * (z / x - 1) if _unit(rep) == "percent" else z - x, _unit(rep))
        if c.values and c.amount is None:
            return f"{first}: the table goes from {_n(x, z)} to {_n(z, x)}."
        return f"{first}: the table gives {gives.replace('up ', 'a rise of ').replace('down ', 'a fall of ')}."
    more = []
    if rep.start_year == "decides":
        more.append(f"it depends on the start: the {s.word}s next to {a} give a different answer" if c.kind == "flat" else
                    f"it depends on the start: counted from the average of {rep.record['around'][0]} to {rep.record['around'][1]}, it is {_change(_way(rep) * rep.around, _unit(rep))}")
    elif rep.start_year == "helps":
        more.append(f"starting in {a} makes it look {'flatter' if c.kind == 'flat' else 'larger'}")
    if rep.seasonal:
        more.append(f"much of it is there every year between {a.split()[0]} and {b.split()[0]}")
    if rep.turned:
        more.append(f"divided by {rep.adjusted[0]}, it went {_change(rep.adjusted[1], 'percent')}")
    if rep.ups_and_downs == "ordinary":
        more.append("it does not show that an earlier change stopped" if c.kind == "flat" else "ordinary ups and downs give this easily")
    against, good = _apart(rep)
    if against:
        if rep.ups_and_downs == "ordinary" and rep.group.answer == "no" and not rep.group.same:
            more[-1] += f", the more so with {rep.group.n} {rep.group.words} to choose from"
        else:
            more.append(against)
    good = f" {good}." if good else ""
    if more:
        return f"{first}, but {', '.join(more[:-1])}{', and ' if len(more) > 1 else ''}{more[-1]}.{good}"
    if rep.ups_and_downs == "more":
        tail = "it is more than ordinary ups and downs" if c.kind != "flat" else "the earlier change did stop or slow down"
        return f"{first}, and {tail}.{good}"
    if rep.ups_and_downs == "unless picked":
        return f"{first}, and it is more than ordinary ups and downs, unless the start was picked to suit it.{good}"
    if rep.ups_and_downs == "unclear":
        return f"{first}. Ordinary ups and downs could explain it, but would not do so often.{good}"
    return f"{first}.{good}"


def _fair(rep):
    """A sentence that the table supports."""
    c, s = rep.claim, rep.series
    if rep.number == "cannot be checked" or rep.values is None:
        return None
    a, b = _when(rep)
    if c.kind == "level":
        return f"{_cap(s.name)}: {_n(rep.values[1])} in {b}." if rep.number != "right" else None
    if c.kind == "first" or c.kind == "record" and c.of == "change":
        r, (x, z) = rep.record, rep.values
        if x is None or c.level is not None:
            return f"{_cap(s.name)}: {_n(rep.values[1])} in {b}."
        text = f"{_cap(s.name)}: {_n(z, x)} in {b}, {_change(100 * (z / x - 1), 'percent') if x > 0 else _change(z - x, 'number')} from {_n(x, z)} in {r['before']}"
        way = "rise" if r["direction"] > 0 else "fall"
        if c.kind == "first":
            return text + (f", the first {way} since {r['since']}." if r["now"] and not r["others"] and r["since"] else ".")
        f = r["found"][r["unit"]]
        if len(set(r["tops"].values())) > 1:
            return text + f", the {'smallest' if c.gentle else 'biggest'} {way} in {'percent' if r['unit'] == 'percent' else 'numbers'}, but not in {'numbers' if r['unit'] == 'percent' else 'percent'}."
        nth = "" if f["rank"] == 1 else f"number {f['rank']} "
        return text + (f", {nth or 'the '}{'smallest ' if c.gentle and not nth else 'biggest ' if not nth else ''}{'of the ' + str(f['n'] + 1) + ' last changes' if nth else way + ' of the last ' + str(f['n'] + 1)}." if r["direction"] * (z - x) > 0 else ".")
    if c.kind == "record":
        r = rep.record
        most = "highest" if r["direction"] > 0 else "lowest"
        nth = r["rank"]
        if nth == 1:
            return f"{_cap(s.name)}: {_n(rep.values[1])} in {b}, the {most} " + (f"since {r['since']}." if r["since"] else f"since the table starts in {s.label(0)}.")
        return f"{_cap(s.name)}: {_n(rep.values[1])} in {b}, number {nth} from the {'top' if r['direction'] > 0 else 'bottom'} of {r['n'] + 1} {s.word}s."
    x, z = rep.values
    unit = _unit(rep)
    plain = _change(100 * (z / x - 1) if unit == "percent" and x > 0 else z - x, unit if x > 0 else "number")
    name = _cap(s.name)
    text = f"{name}: {_n(z, x)} in {b}, {plain} from {_n(x, z)} in {a}" if z != x else f"{name}: {_n(z)} in {b}, the same as in {a}"
    if rep.rate:
        text += f", or {_change(_way(rep) * rep.rate['ends'], unit)}{_each(c)}"
    if rep.season is not None and rep.season * (z - x) > 0:
        text += f", of which about {_n(abs(rep.season), sig=2)} comes every year between these months"
    elif rep.start_year in ("decides", "helps", "hurts") and rep.around is not None:
        lo, hi = rep.record["around"]
        text += f", and {_change(_way(rep) * rep.around, unit)} from the average of {lo} to {hi}"
    if rep.adjusted:
        text += f". Divided by {rep.adjusted[0]}, that is {_change(rep.adjusted[1], 'percent')}"
    if rep.group is not None and rep.group.average is not None:
        g = rep.group
        text += f". The average of all {g.n} {g.words} {_went(g.average, unit)}" if g.n > 2 else "".join(f". {_cap(r[0])} {_went(r[3], unit)}" for r in g.rows if r[0] != g.name and math.isfinite(r[3]))
    if rep.ups_and_downs == "ordinary" and c.kind != "flat":
        text += ". Changes like this are common in this series"
    return text + "."


def claim_text(rep):
    c, s = rep.claim, rep.series
    out = _wrapped("RESULT: " + _result(rep), "", "        ")
    out += ["", *_wrapped(f'The claim:   "{c.text}"', "", "             "), *_wrapped(f"Read as:     {_reading(rep)}", "", "             ")]
    if c.ignored:
        out += _wrapped("Left out:    " + "; ".join(f'"{x}"' for x in c.ignored), "", "             ")
    if rep.number == "cannot be checked":
        if rep.values and rep.values[0] is not None and all(map(math.isfinite, rep.values)):
            out += ["", *_wrapped(_facts(rep), "", "")]
        out += [line for x in rep.notes for line in ["", *_wrapped(x, "", "")]]
        return "\n".join(out)
    out += ["", *_wrapped(f"1. IS THE NUMBER RIGHT? {ANSWER[rep.number]}." if c.kind in ("change", "level") else f"1. IS IT RIGHT? {ANSWER[rep.number]}.", "", "")]
    for x in _one(rep) + rep.notes:
        out += _wrapped(x, "   ", "   ")
    if rep.others:
        head = f". {START[rep.start_year]}" if rep.start_year else ""
        out += ["", "2. DOES IT DEPEND ON THE START?" + head[1:] + ("." if head else "")]
        for x in _two(rep):
            out += _wrapped(x, "   ", "   ")
        out += [""] + [" " + x for x in _table(rep)]
    if rep.ups_and_downs:
        k = "3" if rep.others else "2"
        flat = c.kind == "flat"
        answer = {"more": "Yes", "unless picked": "Yes, unless the start was picked", "ordinary": "This does not show it"}.get(rep.ups_and_downs, LUCK[rep.ups_and_downs]) if flat else LUCK[rep.ups_and_downs]
        out += ["", f"{k}. {'DID AN EARLIER CHANGE STOP' if flat else 'COULD IT BE ORDINARY UPS AND DOWNS'}? {answer}."]
        for x in _three(rep):
            out += _wrapped(x, "   ", "   ")
    if rep.group is not None:
        g = rep.group
        k = 2 + bool(rep.others) + bool(rep.ups_and_downs)
        lines, table = _group(rep)
        others = f"THE {g.n} {g.words.upper()}"
        head = f"{k}. " + (f"HOW DOES IT COMPARE AMONG {others}?" if c.kind == "level" else f"IS THE OTHER {g.word.upper()} DIFFERENT?" if g.n == 2 else
                           f"DOES IT STAND OUT AMONG {others}?")
        answer = f" {STANDS[g.answer]}." if g.answer else ""
        out += ["", *_wrapped(head + answer, "", "   ")]
        for x in lines:
            out += _wrapped(x, "   ", "   ")
        out += ([""] + [" " + x for x in table]) if table else []
    fair = _fair(rep)
    if fair:
        out += ["", "A FAIR WAY TO SAY IT", *_wrapped(fair, "   ", "   ")]
    if rep.later:
        z = rep.values[1]
        label, x = rep.later[-1]
        out += ["", "SINCE THEN", *_wrapped(f"The table goes on after the claim: {s.name} was {_n(x, z)} in {label}, {_change(x - z, 'number')} from {s.label(rep.end)}.", "   ", "   ")]
    out += ["", "WHAT THIS DOES NOT TELL YOU",
            *_wrapped("Whether the table is the right one for the claim, whether it was counted in the same way in all years, and why anything changed.", "   ", "   ")]
    return "\n".join(out)


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


def claim_dict(rep):
    c = rep.claim
    a, b = _when(rep)
    return _clean({
        "claim": c.text, "read_as": _reading(rep), "left_out": c.ignored, "result": _result(rep), "ok": bool(rep.ok), "number": rep.number, "why": rep.why,
        "claimed": c.amount, "unit": c.unit, "every": c.every, "actual": rep.actual, "start": a, "end": b, "values": rep.values, "instead": rep.instead,
        "start_year": rep.start_year, "from_years_around": rep.around, "line": rep.line, "other_starts": rep.others,
        "ups_and_downs": rep.ups_and_downs, "chance": rep.chance, "chance_one_sided": rep.one_sided, "chance_line": rep.line_chance, "chance_if_picked": rep.picked, "divided": rep.adjusted,
        "later": rep.later, "fair": _fair(rep), "notes": rep.notes, "group": None if rep.group is None else {k: v for k, v in vars(rep.group).items() if k != "lines"}})
