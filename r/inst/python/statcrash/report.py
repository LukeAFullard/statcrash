"""Plain-language reports."""
from __future__ import annotations

import textwrap

import numpy as np

from . import table as T
from .designs import describe
from .engine import LIMITS


def pct(x):
    return f"{100 * x:.1f}%" if x < 0.0995 else f"{100 * x:.0f}%"


def p_fmt(p):
    return "NaN" if p != p else f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def numbers(a, limit=40):
    a = np.asarray(a)
    if a.ndim > 1:
        return str(a.tolist())
    s = [np.format_float_positional(v, precision=4, trim="-") for v in a[:limit].astype(float) + 0.0]
    return "[" + ", ".join(s) + (f", ... {len(a)} values" if len(a) > limit else "") + "]"


def _rate_line(m, interval):
    lo, hi = m.interval
    if interval:
        return (f"the 95% interval misses the truth {pct(m.rate)} of the time instead of 5% "
                f"(99% CI {pct(lo)} to {pct(hi)})")
    return (f"false alarms {pct(m.rate)} of the time at the {m.alpha:.0%} level "
            f"(99% CI {pct(lo)} to {pct(hi)})")


def verdict(rep):
    if rep.blind:
        return "BLIND: misses even an enormous effect"
    if any(f.level == "ideal" for f in rep.findings):
        return "FALSE ALARMS even on ideal data"
    if rep.findings:
        return "FALSE ALARMS on everyday data" if rep.overall.widespread else "FALSE ALARMS in particular cases"
    if rep.serious_broken:
        return "INCONSISTENT: the answer changes when the data have not"
    if rep.overcautious:
        return "OVERCAUTIOUS: safe, but wastes the data"
    return "no problem found"


def to_text(rep):
    d = rep.design
    words = describe(d, rep.baseline.scenario)
    L = [f"{rep.name}: {verdict(rep)}",
         (f"  design: {d.name}{' (worked out from behaviour)' if rep.inferred else ''}; "
          f"null: {d.null}"),
         f"  plain data{f' ({words})' if words else ''}: {_rate_line(rep.baseline, rep.interval)}"]
    o = rep.overall
    L.append(f"  all kinds of data tried, on average: {'misses the truth' if rep.interval else 'false alarms'} "
             f"{pct(o.rates[0])} of the time (99% CI {pct(o.interval[0])} to {pct(o.interval[1])})")
    if rep.power:
        L.append("  finds a very large " + ", ".join(
            f"{k} {v:.0%} of the time" + (f" (no answer {rep.no_answer[k]:.0%})" if rep.no_answer[k] >= 0.02 else "")
            for k, v in rep.power.items()))
    for i, f in enumerate(rep.findings, 1):
        kind = "ideal data (bell-shaped, not rounded)" if f.level == "ideal" else "everyday data"
        L += ["", f"  Problem {i}, on {kind}",
              f"    simplest case: {describe(d, f.simplest.scenario)}",
              f"      {_rate_line(f.simplest, rep.interval)}"]
        if f.worst.scenario != f.simplest.scenario:
            L += [f"    worst case found: {describe(d, f.worst.scenario)}",
                  f"      {_rate_line(f.worst, rep.interval)}"]
        for k, row in f.where.items():
            i_ = f.simplest.alpha_index
            L.append(f"    by {k}: " + "  ".join(f"{v}: {pct(t.rate(i_))}" for v, t in row))
        if f.witness:
            w = f.witness
            L.append(f"    see for yourself: reports p = {p_fmt(w['reported'])}, "
                     f"but the exact permutation answer is p = {p_fmt(w['exact'])}")
            L += [f"      {numbers(a)}" for a in w["data"]]
    for b in rep.broken:
        mark = "" if b.serious else " (minor)"
        after = b.error or f"p = {p_fmt(b.after)}"
        L += ["", f"  Inconsistent{mark}: {b.change}",
              f"    p = {p_fmt(b.before)} becomes {after}; affects {b.share:.0%} of data sets tried"]
        L += [f"      {numbers(a)}" for a in b.data]
    if rep.overcautious:
        L += ["", f"  Overcautious with {describe(d, rep.cautious.scenario)}: only "
              f"{pct(rep.cautious.rate)} false alarms where 5% is allowed, so real effects are missed"]
    if rep.failures:
        sc, share, err = rep.failures
        L += ["", f"  Gives no answer for {share:.0%} of data sets with {describe(d, sc)}: {err}"]
    if rep.stochastic:
        L += ["", "  The answer differs between calls on the same data, so consistency was not checked."]
    if rep.unconfirmed:
        L += ["", f"  {rep.unconfirmed} suspicion(s) did not survive a check with fresh data and are not listed."]
    if rep.cut_short:
        L += ["", "  The hunt was cut short because the function is slow: it covered less than planned."]
    L += ["", f"  {rep.sims:,} simulated data sets, {rep.seconds:.0f} s"]
    return "\n".join(L)


def to_dict(rep):
    def m(x):
        return {"scenario": x.scenario, "words": describe(rep.design, x.scenario), "alpha": x.alpha,
                "rate": x.rate, "ci99": list(x.interval), "sims": x.tally.n}
    return {
        "name": rep.name, "design": rep.design.name, "verdict": verdict(rep), "ok": rep.ok,
        "baseline": m(rep.baseline), "power": rep.power, "no_answer": rep.no_answer,
        "overall": {"rate": rep.overall.rates[0], "rate_at_1pct": rep.overall.rates[1], "ci99": list(rep.overall.interval),
                    "scenarios": rep.overall.scenarios}, "blind": rep.blind,
        "overcautious": rep.overcautious and m(rep.cautious),
        "findings": [{
            "level": f.level, "simplest": m(f.simplest), "worst": m(f.worst),
            "where": {k: [[v, t.rate(f.simplest.alpha_index)] for v, t in row] for k, row in f.where.items()},
            "witness": f.witness and {"data": [np.asarray(a).tolist() for a in f.witness["data"]],
                                      "reported": f.witness["reported"], "exact": f.witness["exact"]},
        } for f in rep.findings],
        "broken": [{"family": b.family, "change": b.change, "before": b.before,
                    "after": None if b.after != b.after else b.after, "error": b.error, "share": b.share,
                    "serious": b.serious, "data": [np.asarray(a).tolist() for a in b.data]}
                   for b in rep.broken],
        "failures": rep.failures and {"words": describe(rep.design, rep.failures[0]),
                                      "share": rep.failures[1], "error": rep.failures[2]},
        "stochastic": rep.stochastic, "unconfirmed": rep.unconfirmed, "cut_short": rep.cut_short, "sims": rep.sims,
        "seconds": round(rep.seconds, 1),
    }


# --------------------------------------------------------------------------- whole analyses
STATUS = {"sound": "sound", "false alarms": "NOT SOUND", "unclear": "unclear", "no answer": "NO ANSWER"}


def _arrangements(scr):
    k = scr.log10_count()
    return f"{round(10 ** k):,} arrangements" if k < 5 else "over 100,000 arrangements"


def _names(names, last="and"):
    names = [f"'{n}'" for n in names]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"


def analysis_verdict(rep):
    """The bottom line in one sentence."""
    n, sound = len(rep.results), rep.sound
    if rep.groupings:
        return f"not settled yet. Rows with the same {rep.groupings[0].by} are alike: are they separate evidence?"
    if n > 1:
        if not sound:
            return f"none of the {n} analyses can be called sound on this table"
        return f"all {n} analyses are sound" if len(sound) == n else f"{len(sound)} of {n} analyses " + (
            "is" if len(sound) == 1 else "are") + f" sound on this table: {_names(sound)}"
    r = rep.results[0]
    if r.status == "sound":
        if rep.looked_at and rep.keep_together is None:
            return f"sound, but only if rows with the same {(rep.nested + rep.looked_at)[0]} are separate evidence"
        return "sound. It keeps its promise of about 5% false alarms"
    if r.status == "false alarms":
        return f"NOT SOUND. With nothing to find, it still reports p <= 0.05 in {pct(r.rate)} of tables like this one"
    if r.status == "unclear":
        lo, hi = r.interval
        return f"unclear. It gives between {pct(lo)} and {pct(hi)} false alarms, where 5% is right"
    return "no answer. The analysis fails on most shuffled copies of the table"


def _instead(r):
    """What to report in place of an analysis's own p-value, and whether that changes the conclusion."""
    s = f"Report its fair p-value, {p_fmt(r.fair)}, not its own {p_fmt(r.reported)}."
    if 0.035 < r.fair < 0.07 and r.reported <= 0.035:
        return s + " That is weaker evidence: borderline at best."
    if (r.fair <= 0.05) == (r.reported <= 0.05):
        return s + f" Both are {'below' if r.fair <= 0.05 else 'above'} 0.05, so the conclusion stays the same."
    return s + " That changes the conclusion."


def _advice(rep):
    """What to do next, most important first."""
    scr, out = rep.scramble, []
    one = scr.unit
    blocks = scr.n_blocks < scr.n
    if rep.groupings:
        g = rep.groupings[0]
        k = max(g.rates, key=g.rates.get)
        it = f"'{k}'" if len(rep.results) > 1 else "the analysis"
        share = f" and share one value of {scr.main}" if g.shares else ""
        out.append(f"Ask yourself: is every row with the same {g.by} separate evidence? They resemble each other{share}, but were "
                   f"shuffled separately. If they belong together, {it} gives {pct(g.rates[k])} false alarms, not "
                   f"{pct(g.before[k])}. Then run this again with keep_together={g.by!r}.")
        if len(rep.groupings) > 1:
            out.append("The same question applies to " + ", ".join(
                f"{o.by} ({pct(max(o.rates.values()))} false alarms)" for o in rep.groupings[1:]) + ".")
    elif rep.nested and rep.keep_together is None:
        out.append(f"Check first: rows with the same {' or '.join(map(str, rep.nested[:3]))} share one value of {scr.main}. If they are "
                   f"not separate evidence, this result is too kind. Run it again with keep_together={rep.nested[0]!r}.")
    elif rep.looked_at and rep.keep_together is None:
        out.append(f"Check first: do rows with the same {' or '.join(map(str, rep.looked_at[:3]))} belong together? This table shows no "
                   "clear sign of it, but if they do, this result is too kind. Run it again with "
                   f"keep_together={rep.looked_at[0]!r}.")
    if not rep.groupings:
        bad = [r for r in rep.results if r.status in ("false alarms", "unclear")]
        sound = [rep[n] for n in rep.sound]
        if sound and len(rep.results) > 1:
            r = rep[rep.best] if rep.best else sound[0]
            why = "" if len(sound) == 1 or not rep.best else " Of the sound ones, it notices the smallest change."
            out.append(f"Use '{r.name}': p = {p_fmt(r.reported)}.{why}")
            if bad:
                out.append(f"Do not rely on the p-value{'s' * (len(bad) > 1)} of {_names([r.name for r in bad])}.")
        elif sound:
            out.append(f"You can rely on its p-value, {p_fmt(sound[0].reported)}"
                       + (", as long as the blocks are right." if blocks else "."))
        elif bad:
            r = min(bad, key=lambda r: (r.status == "false alarms", r.rate))
            out.append(("" if len(rep.results) == 1 else f"Take '{r.name}'. ") + _instead(r) + " The fair p-value holds "
                       "even though the analysis " + ("is not sound." if r.status == "false alarms" else "may not be sound."))
            if blocks and scr.kind == "swap":
                out.append(f"Or try a sound analysis: work out one difference between the groups for each {one}, then test those differences.")
            elif blocks:
                out.append(f"Or try an analysis that is usually sound: reduce each {one} to one value, such as its average or median, and test "
                           "those. Then check that one too.")
            elif r.status == "false alarms":
                out.append("Or try a method that assumes less, such as one based on ranks.")
            else:
                out.append("Or run it again with more runs=, since it is only slightly over the limit.")
            if r.status == "unclear" and blocks:
                out.append(f"Why unclear? It depends on how much one {one} differs from the next, and {scr.n_blocks} are too few to show "
                           f"that. More rows for each {one} would not help. More of them would, and so would more tables like this "
                           "one, checked together with by=.")
    if rep.neighbours and not any(g.by in ("year", "month", "day") for g in rep.groupings):
        what, r = rep.neighbours
        out.append(f"Be careful with p-values close to 0.05: {'rows next to each other in time' if what == 'single rows' else 'neighbouring blocks'} "
                   f"resemble each other (correlation {r:.2f}), so the true false-alarm rate may be higher than shown. "
                   "Longer blocks would help.")
    if scr.log10_count() < 2:
        out.append(f"Do not expect much: there are only {_arrangements(scr)}, so no analysis of this table can give a fair p-value "
                   f"below {10 ** -scr.log10_count():.2g}.")
    if rep.pick_best and rep.pick_best.rate() > LIMITS[0]:
        out.append(f"Choose one analysis and stay with it. Running {'both' if len(rep.results) == 2 else f'all {len(rep.results)}'} and reporting the smallest p-value gives "
                   f"{pct(rep.pick_best.rate())} false alarms.")
    for r in [r for r in rep.results if r.tally.failed][:2]:
        out.append(f"Look at why '{r.name}' gave no answer for {r.tally.failed / r.tally.n:.0%} of shuffled copies: {r.tally.error}.")
    return out


def _wrapped(text, first, rest, width=110):
    return textwrap.wrap(text, width, initial_indent=first, subsequent_indent=rest, break_long_words=False, break_on_hyphens=False)


def analysis_text(rep):
    scr, plant = rep.scramble, rep.plant
    blocks = scr.n_blocks < scr.n
    tested = any(r.curve for r in rep.results)
    head = ["Analysis", "Verdict", "False alarms", "Its p-value", "Fair p-value"] + ["Notices 80% of the time"] * tested
    rows = []
    for r in rep.results:
        lo, hi = r.interval
        doubted = r.status == "sound" and r.name not in rep.sound
        rows.append([r.name, "not settled" if doubted else STATUS[r.status], f"{pct(r.rate)} ({pct(lo)} to {pct(hi)})",
                     p_fmt(r.reported), "-" if doubted else p_fmt(r.fair)])
        if tested:
            w = plant.in_words(r.detects) if r.detects is not None else f"not even {plant.in_words(plant.most)}"
            rows[-1].append(w if r.curve else "-")
    wide = [max(len(row[c]) for row in [head] + rows) for c in range(len(head))]
    L = _wrapped(f"RESULT: {analysis_verdict(rep)}.".replace("?.", "?"), "", "  ")
    L += [""] + ["  " + "   ".join(v.ljust(w) for v, w in zip(row, wide)).rstrip() for row in [head] + rows]
    L += ["", "WHAT TO DO"]
    for a in _advice(rep):
        L += _wrapped(a, "  - ", "    ")
    L += ["", "WHAT THE COLUMNS MEAN"]
    L += _wrapped("False alarms: how often it reports p <= 0.05 when there is nothing to find. About 5% is right."
                  + (f" In brackets: the range for tables like this one, because {scr.n_blocks} blocks show only roughly how much "
                     f"one {scr.unit} differs from the next." if blocks else ""), "  ", "    ")
    L += _wrapped("Fair p-value: the share of shuffled copies that look at least as striking as your table.", "  ", "    ")
    if tested:
        L += _wrapped(f"Notices 80% of the time: the smallest real change in {rep.outcome} it would usually find, {plant.where()}. "
                      "Given for sound analyses only.", "  ", "    ")
    L += ["", "WHAT WAS DONE"]
    L += _wrapped(f"Shuffled {', '.join(rep.no_effect + scr.also)} {rep.runs:,} times, in a table of {rep.rows:,} rows, and ran "
                  "everything again each time.", "  ", "    ")
    L += _wrapped(f"What moved: {scr.describe()}; {_arrangements(scr)}.", "  ", "    ")
    L += _wrapped(f"What was measured: {rep.outcome}{' (worked out by trying)' if rep.inferred else ''}{plant.form.describe()}. "
                  f"Time: {max(rep.seconds, 1):.0f} s.", "  ", "    ")
    return "\n".join(L)


def analysis_dict(rep):
    return {
        "verdict": analysis_verdict(rep), "advice": _advice(rep), "ok": rep.ok, "rows": rep.rows, "outcome": rep.outcome,
        "no_effect": rep.no_effect, "also_scrambled": rep.scramble.also, "moves": rep.scramble.describe(),
        "kind": rep.scramble.kind, "blocks": rep.scramble.n_blocks, "log10_arrangements": rep.scramble.log10_count(),
        "runs": rep.runs, "best": rep.best, "effect": rep.plant.kind,
        "sound": rep.sound, "analyses": [{"name": r.name, "status": r.status, "rate": r.rate, "rate_at_1pct": r.tally.rate(1),
                      "range": list(r.interval), "reported": r.reported, "fair_p": r.fair, "cut": r.cut,
                      "detects": r.detects, "detects_words": None if r.detects is None else rep.plant.in_words(r.detects),
                      "curve": sorted(r.curve.items()), "failed": r.tally.failed, "error": r.tally.error}
                     for r in rep.results],
        "pick_best_rate": rep.pick_best and rep.pick_best.rate(),
        "groupings": [{"by": g.by, "rates": g.rates, "before": g.before, "p": g.p} for g in rep.groupings],
        "looked_at": rep.looked_at, "nested": rep.nested, "neighbours": rep.neighbours, "seconds": round(rep.seconds, 1),
    }


# --------------------------------------------------------------------------- intervals
FIT = {"sound": "sound", "misses": "NOT SOUND", "unclear": "unclear", "no answer": "NO ANSWER"}


def _num(v):
    if v != v or abs(v) == float("inf"):
        return "no limit" if v == v else "NaN"
    s = f"{v:.3g}"
    return f"{v:,.0f}" if "e+" in s else s


def _span(pair):
    lo, hi = pair[-2:]
    if lo == -float("inf"):
        return "no limits" if hi == float("inf") else f"below {_num(hi)}"
    if hi == float("inf"):
        return f"above {_num(lo)}"
    digits = int(np.clip(2 - np.floor(np.log10(hi - lo)), 0, 12)) if hi > lo else 3
    return f"{lo:,.{digits}f} to {hi:,.{digits}f}"


def _measure(rep, r):
    """What the interval is about, in words."""
    m, scr = r.meaning, rep.scramble
    if m is None:
        return "not known"
    what = {"log ratio": "log of a ratio", "percent": "change in percent", "fraction": "change as a fraction"}.get(m.measure, m.measure)
    logs = next((k for k in ("log2", "log10") if m.per.startswith(k)), "")
    per = m.per[len(logs):].strip()
    what = f"{logs} of a ratio" if logs else what
    if scr.numeric:
        return f"{what} in {rep.outcome}, {per or 'for each step in ' + scr.main}"
    target = m.target if m.target is not None else r.compared
    other = next((v for v in scr.levels if v != target), "") if len(scr.levels) == 2 else "other rows"
    if m.unit < 0:
        target, other = other, target
    who = " against ".join(v if v == "other rows" else f"{scr.main} {T.short(v)}" for v in (target, other))
    return f"{what} in {rep.outcome}, {who}" + (f" ({per})" if per else "")


def interval_verdict(rep):
    """The bottom line in one sentence."""
    n, sound, promise = len(rep.results), rep.sound, f"{100 * rep.level:g}%"
    if rep.groupings:
        return f"not settled yet. Rows with the same {rep.groupings[0].by} are alike: are they separate evidence?"
    if n > 1:
        if not sound:
            return f"none of the {n} intervals can be called sound on this table"
        return f"all {n} intervals are sound" if len(sound) == n else f"{len(sound)} of {n} intervals " + (
            "is" if len(sound) == 1 else "are") + f" sound on this table: {_names(sound)}"
    r = rep.results[0]
    if r.status == "sound":
        if rep.looked_at and rep.keep_together is None:
            return f"sound, but only if rows with the same {(rep.nested + rep.looked_at)[0]} are separate evidence"
        return f"sound. The interval contains the truth {'at least' if r.wide else 'about'} as often as it promises, {promise} of the time"
    if r.status == "misses":
        return f"NOT SOUND. The {promise} interval contains the truth only {pct(r.contains)} of the time"
    if r.status == "unclear":
        lo, hi = r.range
        return f"unclear. The {promise} interval contains the truth between {pct(lo)} and {pct(hi)} of the time"
    return "no answer. The analysis fails on most shuffled copies of the table"


def _nothing_there(pair, meaning):
    """Does the interval leave "no effect" open?"""
    lo, hi = pair[-2:]
    zero = float(meaning.back(0.0))
    return lo <= zero <= hi


def _fairer(r):
    """What to report in place of an analysis's own interval, and whether that changes the conclusion."""
    if r.fair is None or not any(abs(v) < float("inf") for v in r.fair):
        return "This table cannot give a fair interval instead: too few blocks can change places."
    s = f"Report the fair interval, {_span(r.fair)}, not its own {_span(r.reported)}."
    own, fair = _nothing_there(r.reported, r.meaning), _nothing_there(r.fair, r.meaning)
    zero = _num(float(r.meaning.back(0.0)))
    if own == fair:
        return s + f" Both {'include' if fair else 'exclude'} {zero} (no effect), so the conclusion stays the same."
    return s + f" It {'includes' if fair else 'excludes'} {zero} (no effect), so that changes the conclusion."


def _interval_advice(rep):
    """What to do next, most important first."""
    scr, out, n = rep.scramble, [], len(rep.results)
    one, blocks = scr.unit, scr.n_blocks < scr.n
    for r in [r for r in rep.results if r.meaning and not r.meaning.sure][:1]:
        k = abs(r.meaning.unit)
        out.append(f"Ask yourself: what does {'the interval' if n == 1 else repr(r.name)} measure? "
                   + (f"When {rep.outcome} changes by 1, it moves by {_num(k)}" if r.meaning.kind == "add" else
                      f"It moves only {_num(k)} times as much as {rep.outcome} does")
                   + ", which is no unit I know. If it should be a plain difference, ratio or slope, it is wrong. Say so with measures=, for "
                   "example measures='difference', to have that checked.")
    if rep.groupings:
        g = rep.groupings[0]
        k = max(g.rates, key=g.rates.get)
        share = f" and share one value of {scr.main}" if g.shares else ""
        it = f"'{k}'" if n > 1 else "the interval"
        out.append(f"Ask yourself: is every row with the same {g.by} separate evidence? They resemble each other{share}, but were "
                   f"shuffled separately. If they belong together, {it} contains the truth only {pct(1 - g.rates[k])} of the time, not "
                   f"{pct(1 - g.before[k])}. Then run this again with keep_together={g.by!r}.")
        return out
    if (rep.nested or rep.looked_at) and rep.keep_together is None:
        k = (rep.nested or rep.looked_at)[0]
        out.append(f"Check first: do rows with the same {k} belong together? If they are not separate evidence, this result is too kind. "
                   f"Run it again with keep_together={k!r}.")
    bad, sound = [r for r in rep.results if r.status in ("misses", "unclear")], [rep[k] for k in rep.sound]
    if sound and n > 1:
        r = rep[rep.best] if rep.best else sound[0]
        out.append(f"Use '{r.name}': {_span(r.reported)}." + (" Of the sound ones, its interval is the narrowest." if len(sound) > 1 and rep.best else ""))
    elif sound:
        out.append(f"You can rely on its interval, {_span(sound[0].reported)}" + (", as long as the blocks are right." if blocks else "."))
    for r in bad if n > 1 or bad else []:
        name = f"'{r.name}'" if n > 1 else "its interval"
        if r.status == "unclear":
            why = f"The interval of {name} may be too narrow." if n > 1 else "The interval may be too narrow."
        elif r.finds is not None:
            why = f"Do not rely on {name}. When {rep.outcome} really changes, its estimate shows only {pct(r.finds)} of that." if r.finds < 1 else (
                f"Do not rely on {name}. Its estimate overstates changes: it shows {pct(r.finds)} of a real one.")
        elif r.stretch > 1.1 and r.stretch < 1000:
            why = f"Do not rely on {name}. It is too narrow: it should be about {r.stretch:.2g} times as wide."
        else:
            why = f"Do not rely on {name}. It misses the truth too often."
        if r.meaning:
            why += " " + (_fairer(r) if not sound or n == 1 else f"Its fair interval would be {_span(r.fair)}." if r.fair else "")
        out.append(why.strip())
    for r in [r for r in rep.results if r.finds is not None and r not in bad]:
        out.append(f"{'The interval' if n == 1 else f'The interval of {r.name!r}'} is wide enough, but take its estimate with care: when {rep.outcome} "
                   f"really changes, it shows about {pct(r.finds)} of that.")
    if rep.form.limits and any(r.finds is not None and r.finds < 1 for r in rep.results):
        shown = next(iter(rep.form.limits.values()))
        out.append(f"Does your analysis put a number in place of results such as {shown}? That makes changes look smaller. A method made for "
                   "such results does not.")
    if bad and not sound and blocks and any(r.finds is None for r in bad):
        out.append(f"Or try an analysis that is usually sound: reduce each {one} to one value, such as its average or median, and work from "
                   "those. Then check that one too.")
    if any(r.status == "unclear" for r in bad) and blocks:
        out.append(f"Why unclear? It depends on how much one {one} differs from the next, and {scr.n_blocks} are too few to show that. More "
                   f"rows for each {one} would not help. More of them would.")
    for r in [r for r in rep.results if r.wide]:
        out.append(f"{'The interval' if n == 1 else repr(r.name)} is wider than it needs to be: {r.stretch:.2g} times that width would do. "
                   "It is safe, but it hides what the table could tell you.")
    for r in [r for r in rep.results if r.meaning is None][:1]:
        why = ("I could not tell whether it is a difference, a ratio or an odds ratio. Say so with measures=." if r.yes_no else
               "its number does not follow a planted change in proportion. That is normal for a correlation. If it is a difference, "
               "ratio or slope, say so with measures=.")
        out.append(f"{'The interval' if n == 1 else repr(r.name)} was checked only on tables with nothing to find, because {why}")
    if rep.neighbours:
        what, c = rep.neighbours
        out.append(f"Be careful: {'rows next to each other in time' if what == 'single rows' else 'neighbouring blocks'} resemble each other "
                   f"(correlation {c:.2f}), so the interval may be narrower than it should be. Longer blocks would help.")
    for r in [r for r in rep.results if r.tally.failed][:2]:
        out.append(f"Look at why '{r.name}' gave no interval for {r.tally.failed / r.tally.n:.0%} of shuffled copies: {r.tally.error}.")
    return out


def interval_text(rep):
    scr, promise = rep.scramble, f"{100 * rep.level:g}%"
    blocks = scr.n_blocks < scr.n
    rows = []
    for r in rep.results:
        lo, hi = r.range
        doubted = r.status == "sound" and r.name not in rep.sound
        rows.append([r.name, "not settled" if doubted else FIT[r.status], f"{pct(r.contains)} ({pct(lo)} to {pct(hi)})",
                     _span(r.reported), "-" if doubted or r.fair is None else _span(r.fair)])
    L = _wrapped(f"RESULT: {interval_verdict(rep)}.".replace("?.", "?"), "", "  ")
    L += [""] + _grid(["Analysis", "Verdict", "Contains the truth", "Its interval", "Fair interval"], rows)
    L += ["", "WHAT TO DO"]
    for a in _interval_advice(rep):
        L += _wrapped(a, "  - ", "    ")
    L += ["", "WHAT THE COLUMNS MEAN"]
    L += _wrapped(f"Contains the truth: how often its interval contains the true change, in tables where that is known. {promise} is right."
                  + (f" In brackets: the range for tables like this one, because {scr.n_blocks} blocks show only roughly how much one "
                     f"{scr.unit} differs from the next." if blocks else ""), "  ", "    ")
    L += _wrapped("Fair interval: all changes that shuffling cannot rule out. It holds even when the analysis is not sound"
                  + (", as long as the blocks are right." if blocks else ".")
                  + (f" There is none here: with too few {'blocks' if blocks else 'rows'} to shuffle, no change can be ruled out."
                     if not doubted and any(r.fair is None and r.meaning and r.status != "no answer" and r.reported[2] > r.reported[1] for r in rep.results) else ""), "  ", "    ")
    L += ["", "WHAT WAS DONE"]
    names = {}
    for r in rep.results:
        names.setdefault(_measure(rep, r), []).append(r.name)
    for what, who in names.items():
        given = all(r.meaning and r.meaning.given for r in rep.results if r.name in who)
        L += _wrapped(f"What {'the interval' if len(names) == 1 else _names(who)} measures: {what}{'' if given or what == 'not known' else ' (worked out by trying)'}.",
                      "  ", "    ")
    L += _wrapped(f"Shuffled {', '.join(rep.no_effect + scr.also)} {rep.runs:,} times, in a table of {rep.rows:,} rows, and ran "
                  "everything again each time.", "  ", "    ")
    exact = [r for r in rep.results if r.meaning and r.meaning.exact]
    tried = [r for r in rep.results if r.planted]
    if exact:
        L += _wrapped(("The interval moves" if len(rep.results) == 1 else "They move" if len(exact) == len(rep.results) else f"{_names([r.name for r in exact])} "
                       + ("moves" if len(exact) == 1 else "move")) + " along exactly with any change planted in the table, so the result holds for changes of any size.", "  ", "    ")
    if tried:
        L += _wrapped(("It was" if len(rep.results) == 1 else f"{_names([r.name for r in tried])} " + ("was" if len(tried) == 1 else "were"))
                      + f" also tried with {len(tried[0].planted)} changes of different sizes planted. The share shown is the lowest.", "  ", "    ")
    L += _wrapped(f"What moved: {scr.describe()}; {_arrangements(scr)}.", "  ", "    ")
    L += _wrapped(f"What was measured: {rep.outcome}{' (worked out by trying)' if rep.inferred else ''}{rep.form.describe()}. "
                  f"Time: {max(rep.seconds, 1):.0f} s.", "  ", "    ")
    return "\n".join(L)


def interval_dict(rep):
    def m(r):
        x = r.meaning
        return x and {"measure": x.measure, "unit": x.unit, "per": x.per, "exact": x.exact, "sure": x.sure, "words": _measure(rep, r)}

    return {
        "verdict": interval_verdict(rep), "advice": _interval_advice(rep), "ok": rep.ok, "rows": rep.rows, "outcome": rep.outcome,
        "no_effect": rep.no_effect, "also_shuffled": rep.scramble.also, "moves": rep.scramble.describe(), "blocks": rep.scramble.n_blocks,
        "log10_arrangements": rep.scramble.log10_count(), "runs": rep.runs, "level": rep.level, "best": rep.best, "sound": rep.sound,
        "analyses": [{"name": r.name, "status": r.status, "contains": r.contains, "range": list(r.range), "reported": list(r.reported),
                      "fair": r.fair and list(r.fair), "stretch": r.stretch, "wide": bool(r.wide), "finds": r.finds, "measures": m(r),
                      "planted": [[size, 1 - t.rate()] for size, t in sorted(r.planted.items())], "failed": r.tally.failed,
                      "error": r.tally.error} for r in rep.results],
        "groupings": [{"by": g.by, "rates": g.rates, "before": g.before, "p": g.p} for g in rep.groupings],
        "looked_at": rep.looked_at, "nested": rep.nested, "neighbours": rep.neighbours, "seconds": round(rep.seconds, 1),
    }


# --------------------------------------------------------------------------- many tables
def many_verdict(rep):
    """The bottom line in one sentence."""
    n, k, sound = len(rep.results), len(rep.tables), rep.sound
    these = f"these {k} tables" if k > 1 else "this table"
    if rep.groupings:
        return f"not settled yet. Rows with the same {rep.groupings[0].by} are alike: are they separate evidence?"
    if n > 1:
        if not sound:
            return f"none of the {n} analyses can be called sound on {these}"
        return (f"all {n} analyses are sound" if len(sound) == n else f"{len(sound)} of {n} analyses "
                + ("is" if len(sound) == 1 else "are") + " sound") + f" on {these}" + ("" if len(sound) == n else f": {_names(sound)}")
    r = rep.results[0]
    if r.status == "sound":
        if rep.looked_at and rep.keep_together is None:
            return f"sound, but only if rows with the same {(rep.nested + rep.looked_at)[0]} are separate evidence"
        return f"sound. Over {these} it gives {pct(r.rate)} false alarms, where 5% is right"
    if r.status == "false alarms":
        return f"NOT SOUND. With nothing to find, it still reports p <= 0.05 in {pct(r.rate)} of tables like these"
    if r.status == "unclear":
        lo, hi = r.interval
        return f"unclear. Over {these} it gives between {pct(lo)} and {pct(hi)} false alarms, where 5% is right"
    return "no answer. The analysis fails on most shuffled copies of the tables"


def _some(names, most=8):
    names = [str(n) for n in names]
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _tables(n):
    return f"{n} table{'s' * (n != 1)}"


def many_advice(rep):
    """What to do next, most important first."""
    n, out, r = len(rep.tables), [], rep[rep.main]
    if rep.groupings:
        g = rep.groupings[0]
        k = max(g.rates, key=g.rates.get)
        it = f"'{k}'" if len(rep.results) > 1 else "the analysis"
        return [f"Ask yourself: is every row with the same {g.by} separate evidence? Such rows resemble each other, but were shuffled "
                f"separately. If they belong together, {it} gives {pct(g.rates[k])} false alarms, not {pct(g.before[k])}. Then run "
                f"this again with keep_together={g.by!r}."]
    asked = (rep.nested + [k for k in rep.looked_at if k not in rep.nested])[:3] if rep.keep_together is None else []
    if asked:
        out.append(f"Check first: do rows with the same {' or '.join(map(str, asked))} belong together? These tables show no clear sign "
                   f"of it, but if they do, this result is too kind. Run it again with keep_together={asked[0]!r}.")
    if len(rep.results) > 1 and r.status == "sound":
        out.append(f"Use '{r.name}'." + (" Of the sound ones, it notices the smallest change." if len(rep.sound) > 1 and rep.best else ""))
    bad = [x.name for x in rep.results if x.status in ("false alarms", "unclear")]
    if bad:
        out.append(f"Do not rely on the p-values of {_names(bad)}." if len(rep.results) > 1 else
                   "Do not rely on its own p-values. The fair p-values hold even though the analysis "
                   + ("is not sound." if r.status == "false alarms" else "may not be sound."))
    fair = [t for t in rep.tables if t.fair[r.name] <= 0.05]
    if n > 1:
        s = f"{len(fair)} of {n} tables {'has' if len(fair) == 1 else 'have'} a fair p-value of 0.05 or less"
        luck = max(1, round(0.05 * n))
        s += f", where luck alone would give about {luck}. " if fair else ". "
        left = rep.holds_up(r.name)
        if left:
            s += f"After allowing for the number of tables, {len(left)} {'is' if len(left) == 1 else 'are'} left: {_some(left)}. Report {'that one' if len(left) == 1 else 'those'}."
        elif fair:
            s += "After allowing for the number of tables, none is left. So no single table stands out, which does not show that nothing is there."
        out.append(s)
    if n > 1 and r.status != "sound":
        wrong = sum(t.reported[r.name] <= 0.05 for t in rep.tables)
        if wrong > len(fair):
            out.append(f"Without this check, you would have reported {_tables(wrong)}.")
    if r.status in ("false alarms", "unclear") and rep.unit:
        out.append(f"Or try an analysis that is usually sound: reduce each {rep.unit} to one value, such as its average or median, and "
                   "test those. Then check that one too.")
    for name, (names, rate) in rep.odd.items():
        out.append(f"Take care with {_some(names)}: blocks differ much more there than in the other tables, and '{name}' gives "
                   f"{pct(rate)} false alarms. Use the fair p-value.")
    line = 0.05 * max(1, len(rep.holds_up())) / len(rep.tables)  # about the fair p-value that a table needs to be left
    small = [t.name for t in rep.tables if t.log10_arrangements < -np.log10(line) - 1e-9]
    if small:
        out.append(f"Do not expect much of {_some(small)}: with so few blocks, no effect is large enough to be left after allowing "
                   f"for {len(rep.tables)} tables.")
    if rep.neighbours and not any(g.by in ("year", "month", "day") for g in rep.groupings):
        what, c = rep.neighbours
        out.append(f"Be careful with p-values close to 0.05: {'rows next to each other in time' if what == 'single rows' else 'neighbouring blocks'} "
                   f"resemble each other (correlation {c:.2f} on average), so the true false-alarm rate may be higher than shown. "
                   "Longer blocks would help.")
    if rep.pick_best and rep.pick_best.rate() > LIMITS[0]:
        out.append(f"Choose one analysis and stay with it. Running {'both' if len(rep.results) == 2 else f'all {len(rep.results)}'} and "
                   f"reporting the smallest p-value gives {pct(rep.pick_best.rate())} false alarms.")
    for x in [x for x in rep.results if x.tally.failed][:2]:
        out.append(f"Look at why '{x.name}' gave no answer for {x.tally.failed / x.tally.n:.0%} of shuffled copies: {x.tally.error}.")
    if rep.skipped:
        out.append(f"{_tables(len(rep.skipped))} {'was' if len(rep.skipped) == 1 else 'were'} left out: "
                   + "; ".join(f"{k} ({why})" for k, why in rep.skipped[:3]) + (f"; and {len(rep.skipped) - 3} more" if len(rep.skipped) > 3 else "") + ".")
    return out


def _grid(head, rows):
    wide = [max(len(str(row[c])) for row in [head] + rows) for c in range(len(head))]
    return ["  " + "   ".join(str(v).ljust(w) for v, w in zip(row, wide)).rstrip() for row in [head] + rows]


def many_text(rep, most=12):
    n, main = len(rep.tables), rep.main
    tested = any(r.curve for r in rep.results)
    blocks = any(r.low is not None for r in rep.results)
    head = ["Analysis", "Verdict", "False alarms", "Its p <= 0.05", "Fair p <= 0.05", f"Left, allowing for {n}"]
    rows = []
    for r in rep.results:
        lo, hi = r.interval
        doubted = r.status == "sound" and r.name not in rep.sound
        rows.append([r.name, "not settled" if doubted else STATUS[r.status], f"{pct(r.rate)} ({pct(lo)} to {pct(hi)})",
                     f"{sum(t.reported[r.name] <= 0.05 for t in rep.tables)} of {n}"]
                    + (["-", "-"] if doubted else [f"{sum(t.fair[r.name] <= 0.05 for t in rep.tables)} of {n}", len(rep.holds_up(r.name))]))
        if tested:
            w = rep.plant.in_words(r.detects) if r.detects is not None else f"not even {rep.plant.in_words(rep.plant.most)}"
            rows[-1].append(w if r.curve else "-")
    L = _wrapped(f"RESULT: {many_verdict(rep)}.".replace("?.", "?"), "", "  ")
    L += [""] + _grid(head + ["Notices 80% of the time"] * tested, rows)
    L += ["", "WHAT TO DO"]
    for a in many_advice(rep):
        L += _wrapped(a, "  - ", "    ")
    if not rep.groupings:
        order = sorted(rep.tables, key=lambda t: (t.fair[main] != t.fair[main], t.fair[main], t.reported[main]))
        with_ = f", with '{main}'" if len(rep.results) > 1 else ""
        L += ["", f"THE TABLES{with_}" + (f" (the {most} with the smallest fair p-values)" if n > most else "")]
        unit = f"{rep.unit}s" if blocks and rep.unit != "block" else "Blocks"
        L += _grid(["Table", "Rows", unit.capitalize(), "Its p-value", "Fair p-value", f"Allowing for {n}"],
                   [[t.name, f"{t.rows:,}", t.blocks, p_fmt(t.reported[main]), p_fmt(t.fair[main]), p_fmt(t.allowed[main])]
                    for t in order[:most]])
        if n > most:
            L.append(f"  All {n} are in report.rows().")
    L += ["", "WHAT THE COLUMNS MEAN"]
    L += _wrapped("False alarms: how often it reports p <= 0.05 when there is nothing to find, over all tables. About 5% is right."
                  + (" In brackets: the range that these tables allow." if blocks else ""), "  ", "    ")
    L += _wrapped("Fair p-value: the share of shuffled copies of a table that look at least as striking as the table itself.", "  ", "    ")
    L += _wrapped(f"Allowing for {n}: the fair p-value after allowing for having looked at {_tables(n)}. Of the tables kept at 0.05, no more than "
                  "about 1 in 20 are false finds, on average.", "  ", "    ")
    if tested:
        L += _wrapped(f"Notices 80% of the time: the smallest real change in {rep.outcome} it would usually find in one table, "
                      f"{rep.plant.where()}. Given for sound analyses only.", "  ", "    ")
    L += ["", "WHAT WAS DONE"]
    size = sorted(t.blocks for t in rep.tables)
    L += _wrapped(f"Shuffled {', '.join(rep.no_effect + rep.also)} {rep.runs:,} times in each of {_tables(n)} ({sum(t.rows for t in rep.tables):,} "
                  f"rows in all), and ran everything again each time. Fair p-values: 199 shuffles"
                  + (f", and up to {rep.shuffles:,} for tables that needed more." if rep.shuffles > 199 else "."), "  ", "    ")
    if blocks:
        L += _wrapped(f"What moved: whole {rep.unit}s, {size[0]} to {size[-1]} in each table.", "  ", "    ")
    L += _wrapped(f"What was measured: {rep.outcome}{' (worked out by trying)' if rep.inferred else ''}{rep.plant.form.describe()}. "
                  f"Time: {max(rep.seconds, 1):.0f} s.", "  ", "    ")
    return "\n".join(L)


def many_dict(rep):
    return {
        "verdict": many_verdict(rep), "advice": many_advice(rep), "ok": rep.ok, "outcome": rep.outcome, "no_effect": rep.no_effect,
        "also_shuffled": rep.also, "best": rep.best, "sound": rep.sound, "main": rep.main, "effect": rep.plant.kind,
        "analyses": [{"name": r.name, "status": r.status, "rate": r.rate, "rate_at_1pct": r.tally.rate(1), "range": list(r.interval),
                      "detects": r.detects, "detects_words": None if r.detects is None else rep.plant.in_words(r.detects),
                      "curve": sorted(r.curve.items()), "failed": r.tally.failed, "error": r.tally.error, "left": rep.holds_up(r.name)}
                     for r in rep.results],
        "tables": [{"name": t.name, "rows": t.rows, "blocks": t.blocks, "log10_arrangements": t.log10_arrangements, "p": t.reported,
                    "fair_p": t.fair, "allowing_for_all": t.allowed} for t in rep.tables],
        "skipped": [list(s) for s in rep.skipped], "odd": {k: [v[0], v[1]] for k, v in rep.odd.items()},
        "pick_best_rate": rep.pick_best and rep.pick_best.rate(),
        "groupings": [{"by": g.by, "rates": g.rates, "before": g.before, "p": g.p} for g in rep.groupings],
        "looked_at": rep.looked_at, "nested": rep.nested, "neighbours": rep.neighbours, "runs": rep.runs, "shuffles": rep.shuffles,
        "seconds": round(rep.seconds, 1),
    }
