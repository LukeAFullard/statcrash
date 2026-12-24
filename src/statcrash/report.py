"""Plain-language reports."""
from __future__ import annotations

import numpy as np

from .designs import describe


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
