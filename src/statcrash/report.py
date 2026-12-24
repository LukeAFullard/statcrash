"""Plain-language reports."""
from __future__ import annotations

import numpy as np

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
STATUS = {"sound": "fine", "false alarms": "TOO MANY", "unclear": "unclear", "no answer": "NO ANSWER"}


def _arrangements(scr):
    k = scr.log10_count()
    return f"{round(10 ** k):,} arrangements" if k < 5 else "over 100,000 arrangements"


def analysis_verdict(rep):
    if rep.groupings:
        g = rep.groupings[0]
        return f"CHECK WHAT MOVES TOGETHER: rows with the same {g.by} are alike"
    n, k = len(rep.results), len(rep.sound)
    if k == n:
        if rep.looked_at and rep.keep_together is None:
            return f"no problem found, but only if rows with the same {(rep.nested + rep.looked_at)[0]} are separate evidence"
        return "no false-alarm problem found"
    if n == 1:
        return {"false alarms": "FALSE ALARMS on this table", "unclear": "unclear: this table cannot show that it is sound",
                "no answer": "gives no answer on most scrambled copies"}[rep.results[0].status]
    return f"{k} of {n} analyses are sound on this table"


def analysis_text(rep):
    scr, plant = rep.scramble, rep.plant
    blocks = scr.n_blocks < scr.n
    L = [f"Whole-analysis check: {analysis_verdict(rep)}",
         f"  table: {rep.rows:,} rows; outcome: {rep.outcome}{' (worked out from behaviour)' if rep.inferred else ''}",
         f"  scrambled {rep.runs:,} times: {', '.join(rep.no_effect + scr.also)}",
         f"  what moves: {scr.describe()}; {_arrangements(scr)}"]
    tested = any(r.curve for r in rep.results)
    head = ["Analysis", "False alarms", "Verdict", "Your table", "Fair p"] + ["Finds 80% of the time"] * tested
    rows = []
    for r in rep.results:
        lo, hi = r.interval
        doubted = r.status == "sound" and r.name not in rep.sound
        rows.append([r.name, f"{pct(r.rate)} ({pct(lo)} to {pct(hi)})",
                     "see WARNING" if doubted else STATUS[r.status], "p = " + p_fmt(r.reported),
                     "-" if doubted else p_fmt(r.fair)])
        if tested:
            w = plant.in_words(r.detects) if r.detects is not None else f"not even {plant.in_words(plant.most)}"
            rows[-1].append(w if r.curve else "-")
    wide = [max(len(row[c]) for row in [head] + rows) for c in range(len(head))]
    L += [""] + ["  " + "   ".join(v.ljust(w) for v, w in zip(row, wide)).rstrip() for row in [head] + rows]
    L += ["", "  False alarms: how often it reports p <= 0.05 when there is nothing to find. About 5% is right."
          + (f" In brackets: the range for\n  tables like this one, since {scr.n_blocks} blocks only show roughly how much "
             "blocks differ." if blocks else ""),
          "  Fair p: how often scrambled copies look at least as striking as your table."]
    if tested:
        L.append(f"  Finds: known changes were planted in {rep.outcome} {plant.where()}. Given for sound analyses only.")
    if rep.pick_best and rep.pick_best.rate() > LIMITS[0]:
        L += ["", f"  Running all {len(rep.results)} and reporting the smallest p-value: {pct(rep.pick_best.rate())} "
              "false alarms."]
    if rep.groupings:
        g = rep.groupings[0]
        k = max(g.rates, key=g.rates.get)
        share = f" and share a value of {scr.main}" if g.shares else ""
        L += ["", f"  WARNING: rows with the same {g.by} resemble each other{share}, but they were scrambled separately.",
              f"    With {g.words} kept whole, '{k}' gives {pct(g.rates[k])} false alarms, not {pct(g.before[k])}.",
              f"    If those rows are not separate evidence, run again with keep_together={g.by!r}."]
        if len(rep.groupings) > 1:
            L.append("    The same goes, less strongly, for: " + ", ".join(
                f"{o.by} ({pct(max(o.rates.values()))})" for o in rep.groupings[1:]) + ".")
    elif rep.nested and rep.keep_together is None:
        L += ["", f"  NOTE: rows with the same {' or '.join(map(str, rep.nested[:3]))} share one value of {scr.main}. If they are "
              "not separate evidence,", f"    this check is too kind: run it again with keep_together={rep.nested[0]!r}."]
    elif rep.looked_at and rep.keep_together is None:
        L += ["", f"  NOTE: do rows with the same {' or '.join(map(str, rep.looked_at[:3]))} belong together? This table shows no clear "
              "sign of it, but if they do,", f"    this check is too kind: run it again with keep_together={rep.looked_at[0]!r}."]
    if rep.neighbours and not any(g.by in ("year", "month", "day") for g in rep.groupings):
        what, r = rep.neighbours
        L += ["", f"  WARNING: {'rows next to each other in time' if what == 'single rows' else 'neighbouring blocks'} "
              f"resemble each other (correlation {r:.2f}),", "    so the true false-alarm rate may be higher than shown. "
              "Try longer blocks."]
    if scr.log10_count() < 2:
        L += ["", f"  WARNING: only {_arrangements(scr)}, so no analysis of this table can give a fair p-value below "
              f"{10 ** -scr.log10_count():.2g}."]
    unclear = [r for r in rep.results if r.status == "unclear"]
    if unclear and blocks:
        L += ["", f"  Unclear: {', '.join(repr(r.name) for r in unclear)}. The answer depends on how much blocks differ, and "
              f"{scr.n_blocks} blocks\n  are too few to show it. An analysis that is sound either way is safer."]
    elif unclear:
        L += ["", f"  Unclear: {', '.join(repr(r.name) for r in unclear)}. Slightly more false alarms than promised. "
              "More runs= may settle it."]
    for r in [r for r in rep.results if r.tally.failed][:2]:
        L += ["", f"  '{r.name}' gave no answer for {r.tally.failed / r.tally.n:.0%} of scrambled copies: {r.tally.error}"]
    if rep.best and len(rep.results) > 1:
        only = len(rep.sound) == 1
        L += ["", f"  Best choice here: '{rep.best}'. It keeps its promise"
              + (", and no other does." if only else " and finds the smallest change.")]
    elif not rep.groupings and not rep.sound:
        L += ["", "  repair_analysis() gives the fair p-value without changing your code."]
    L += ["", f"  {max(rep.seconds, 1):.0f} s"]
    return "\n".join(L)


def analysis_dict(rep):
    return {
        "verdict": analysis_verdict(rep), "ok": rep.ok, "rows": rep.rows, "outcome": rep.outcome,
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
