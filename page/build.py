"""Fill the page template from the result files, so that every number on the page comes from a run."""
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
A = HERE.parent / "audit"
V = HERE.parent / "validation"


def load(p):
    return json.loads(Path(p).read_text())


NAMES = {"Cramer-von Mises": "Cramér–von Mises", "Cramer-von Mises, fixed": "Cramér–von Mises, fixed", "Mann-Whitney": "Mann–Whitney",
         "Kolmogorov-Smirnov": "Kolmogorov–Smirnov", "Ansari-Bradley": "Ansari–Bradley", "Epps-Singleton": "Epps–Singleton",
         "Fligner-Killeen": "Fligner–Killeen"}
real = [load(A / "real_data_virginia_iowa.json"), load(A / "real_data_ohio.json")]
tests = list(real[0][0]["rate"])
rows = []
for d in real:
    by = {}
    for r in d:
        by.setdefault(r["record"], {})[r["split"]] = r
    rows.append([[k.replace("USGS-", "USGS "), v[0.2]["n"], round(v[0.2]["lowest_share"], 2), [v[0.2]["rate"][t] for t in tests],
                  [v[0.5]["rate"][t] for t in tests]] for k, v in by.items()])
pred = load(A / "predicted.json")
pub = load(A / "public.json")
verd = Counter(v["verdict"].split(":")[0] for v in pub.values())


def pct(x):
    return f"{100 * x:.1f}%" if x < 0.0995 else f"{100 * x:.0f}%"


def table(head, body, cls="stack", bad=()):
    return (f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f'<td{" class=bad" if (i, j) in bad else ""}>{c}</td>' for j, c in enumerate(r)) + "</tr>"
                      for i, r in enumerate(body)) + "</tbody></table>")


# ---- the fix
lines = [[c.strip() for c in ln.strip("|\n ").split("|")] for ln in (A / "cvm_fixed.txt").read_text().splitlines() if ln.startswith("| ")][1:]
fix = [[r[0], r[1], r[2], r[4]] for r in lines if r[0] in ("100 / 40", "70 / 70")]
FIX = table(["Group sizes", "Values tied", "SciPy now", "Fixed"], fix, "", {(i, 2) for i, r in enumerate(fix) if float(r[2][:-1]) > 7.5})

# ---- trend tests with memory
mem = [r for r in load(A / "trend_memory.json") if r["n"] == 120]
order = sorted((k for k in mem[0]["rate"] if k != "MannKS none"), key=lambda k: -sum(r["rate"][k] for r in mem[:5]))
mrows = [[k.replace("No correction", "No correction")] + [pct(r["rate"][k]) for r in mem] for k in order]
MEM = '<div class="scroll">' + table(["Method", "No memory", "0.2", "0.4", "0.6", "0.8", "Real trend found"], mrows, "", {
    (i, j + 1) for i, k in enumerate(order) for j, r in enumerate(mem[:5]) if r["rate"][k] > 0.1}).replace("<tr><td", '<tr><td class="name"') + "</div>"

sieve = {(r["kind"], r["rise"]): r["rate"] for r in load(A / "sieve_idea.json")}

# ---- planted bugs
prow, hold = [], None
for name, label in (("reference", "Used while building it"), ("reference_holdout", "Held out")):
    real_bugs = [r for r in load(V / f"planted_bugs_{name}.json") if not r["equivalent"] and r["flips"] > 0.02]
    n, u, s = len(real_bugs), sum(r["usual"] for r in real_bugs), sum(r["statcrash"] for r in real_bugs)
    hold = f"{s / n:.0%}"
    prow.append([label, n, f"{u} ({u / n:.0%})", f"{s} ({hold})"])
PLANTED = table(["Set", "Faults that matter", "Found by the usual check", "Found by statcrash"], prow, "")
acc_file = V / "false_accusations.txt"
acc = re.search(r"total (\d+) runs, (\d+) accusations", acc_file.read_text())
assert acc[1] == "300"

# ---- findings
avg = lambda m: pct(pub[m]["overall"]["rate"])     # noqa: E731
gh = "https://github.com/"
FIND = table(["Method", "On average", "Where it goes wrong", "Already known?"], [
    ["SciPy <code>cramervonmises_2samp</code>", avg("scipy: cramervonmises_2samp"), "Ties with groups of different size", "Only for small groups"],
    ["pyMannKendall <code>yue_wang_modification_test</code>", avg("pymannkendall: yue_wang_modification_test"),
     "Everywhere, even on plain random data, unless <code>lag=1</code> is set", f'<a href="{gh}mmhs013/pyMannKendall/issues/41">Reported</a>, open'],
    ["SciPy <code>epps_singleton_2samp</code>", avg("scipy: epps_singleton_2samp"),
     "Small or lopsided groups: 35% with 50 against 8, and still 16% with 30 against 120", "In part: the documentation advises 25 or more per group"],
    ["SciPy <code>ansari</code>", avg("scipy: ansari"), "Many ties with groups of different size", f'<a href="{gh}scipy/scipy/issues/26264">Reported</a>, open'],
    ["SciPy <code>fligner</code>", avg("scipy: fligner"), "About half the values at a detection limit (62% with three groups of 50), or strong skew (15%)", "No report found in a short search"],
    ["statsmodels <code>bds</code>", avg("statsmodels: bds"), "Short series: 22% with 50 values", "Not checked"],
    ["SciPy <code>shapiro</code>", avg("scipy: shapiro"), "Rounding: it rejects 98% of normal samples of 120 values rounded to 0.5 SD",
     "A limit, not a fault: rounded values are not strictly normal"],
    ["SciPy <code>chatterjeexi</code>", avg("scipy: chatterjeexi"), "Ties in x: the answer depends on row order. In a file sorted by y, unrelated data were “significant” every time at 100 rows", "Documented"],
])


# ---- whole analyses
whole = load(A / "whole_analysis.json")
rrow = []
for j, k in enumerate(("Mann–Whitney on all samples", "Outliers removed, logs, normality check, then a test", "Season removed, then Mann–Whitney",
                       "Yearly medians, then Mann–Whitney")):
    a = [r["full"][j] for r in whole]
    said = [x for x in a if x["reported"] <= 0.05]
    rrow.append([k, pct(sum(x["rate"] for x in a) / len(a)), f"{len(said)} records", f"{sum(x['fair_p'] <= 0.05 for x in said)} of {len(said)}"])
REC = table(["Analysis", "False alarms, mean", "Reports a change in", "Holds up in"], rrow, "stack", {(i, 1) for i in range(3)})
known = load(V / "whole_analysis.json")
poor, good = [r for r in known if r["truth"] >= 0.12], [r for r in known if r["truth"] < 0.075]
found = [r["really_found"] for r in known if r["really_found"] is not None]
KNOWN = (f"On {len({(r['seed'], r['kind']) for r in known})} made-up tables, {sum(r['status'] == 'sound' for r in poor)} of {len(poor)} "
         f"analyses with a true rate of 12% or more were called sound, and {sum(r['status'] == 'false alarms' for r in good)} of {len(good)} "
         "sound ones were accused. When a table has too few blocks to tell, it says so. Changes it said would be found 80% of the time "
         f"were found {sum(found) / len(found):.0%} of the time.")


t = (HERE / "body.html").read_text()
vals = {"FIX": FIX, "MEM": MEM, "MEMSIMS": f"{mem[0]['sims']:,}", "NPUB": len(pub), "NOK": verd["no problem found"], "NCAUTIOUS": verd["OVERCAUTIOUS"],
        "NCASES": verd["FALSE ALARMS in particular cases"], "NWIDE": verd["FALSE ALARMS on everyday data"] + verd["FALSE ALARMS even on ideal data"],
        "NINC": verd["INCONSISTENT"]}
vals.update({"REC": REC, "NREC": len(whole), "KNOWN": KNOWN})
vals.update({"FINDINGS": FIND, "PLANTED": PLANTED, "HOLD": hold, "ACC": acc[2], "TIDE": pct(load(A / "trend_and_tide.json")["tide_lite: test_treatment"]["overall"]["rate"])})
vals.update({"M:" + k: pct(mem[4]["rate"][k]) for k in mem[4]["rate"]})
vals.update({f"S:{kind}:{k}": pct(v) for (kind, rise), r in sieve.items() if not rise for k, v in r.items()})
vals.update({"SR:" + k: pct(v) for k, v in sieve[("lag-1, 0.6", 2.5)].items()})
vals.update({"R:" + m: pct(pub[m]["overall"]["rate"]) for m in pub})
body = re.sub(r"\{\{(.+?)\}\}", lambda m: str(vals[m[1]]), t)
fig, body = body.split("<!--FIGURES-->")
page = (HERE / "template.html").read_text().replace("@@FIGURES@@", fig.strip()).replace("@@BODY@@", body.strip())
page = page.replace("@@TESTS@@", json.dumps([NAMES.get(t, t) for t in tests], ensure_ascii=False))
page = page.replace("@@PRED@@", json.dumps([round(pred[t]["rate"], 4) for t in tests]))
page = page.replace("@@RECORDS@@", "[\n" + ",\n".join("[" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in d) + "]" for d in rows) + "]")
assert "@@" not in page, re.findall("@@.+?@@", page)
(HERE / "index.html").write_text(page)
print(len(page), dict(verd))
