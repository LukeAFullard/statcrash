"""Break eight correct tests one small edit at a time and count how many breaks are noticed.

Compared with the usual check: simulate one ordinary case (normal data, n = 30) and see whether about 5%
of the results are significant.
"""
import ast
import copy
import inspect
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib

SET = sys.argv[1] if len(sys.argv) > 1 else "reference"
ref = importlib.import_module(SET)

import statcrash as sc
from statcrash.engine import run_batch

warnings.filterwarnings("ignore")
SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


def edits(tree):
    """Every single-edit variant of the function: (description, tree)."""
    nodes = [n for n in ast.walk(tree)]
    for i, n in enumerate(nodes):
        def variant(change, label):
            t = copy.deepcopy(tree)
            m = [x for x in ast.walk(t)][i]
            change(m)
            return f"line {n.lineno}: {label}", ast.fix_missing_locations(t)
        if isinstance(n, ast.BinOp) and type(n.op) in SWAP:
            new = SWAP[type(n.op)]
            yield variant(lambda m, new=new: setattr(m, "op", new()), f"{ast.unparse(n)}: {type(n.op).__name__} to {new.__name__}")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            for v in ({n.value + 1, n.value - 1} if isinstance(n.value, int) else {n.value * 2, 0.0}):
                yield variant(lambda m, v=v: setattr(m, "value", v), f"constant {n.value} to {v}")
        if isinstance(n, ast.Call) and ast.unparse(n.func) in ("abs", "np.sqrt", "np.sign") and len(n.args) == 1:
            def drop(m):
                m.func, m.args, m.keywords = ast.Name("float", ast.Load()), m.args, []
            yield variant(drop, f"{ast.unparse(n)}: {ast.unparse(n.func)} dropped")


def build(tree):
    ns = {}
    exec(compile(ast.Module([tree], []), "<mutant>", "exec"), {**vars(ref)}, ns)
    return next(iter(ns.values()))


def mutants():
    out = []
    for name, design in ref.DESIGN.items():
        tree = ast.parse(inspect.getsource(getattr(ref, name))).body[0]
        for label, t in edits(tree):
            out.append((name, design, label, ast.unparse(t)))
    return out


def judge(job):
    name, design, label, src = job
    fn, good = build(ast.parse(src).body[0]), getattr(ref, name)
    d = sc.DESIGNS[design]
    rng = np.random.default_rng(0)
    axes = d.active_axes()
    diff = tried = flips = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(500):                      # an edit that never changes the answer is not a bug
            s = {k: a.levels[rng.integers(len(a.levels))] for k, a in axes.items()}
            s = {**d.plain(axes), **s}
            if design == "k-sample":
                s["groups"] = 3
            args = d.generate(rng, s)
            try:
                p = good(*args)
            except Exception:
                continue
            if not np.isfinite(p):
                continue
            tried += 1
            try:
                q = float(fn(*args))
            except Exception:
                q = np.nan
            diff += not (abs(p - q) <= 1e-9)
            flips += (p <= 0.05) != (q <= 0.05)
    if diff == 0:
        return {"name": name, "edit": label, "equivalent": True}
    plain = {**d.plain(axes), **({"groups": 3} if design == "k-sample" else {})}
    t = run_batch(fn, lambda r: d.generate(r, plain), 1, 1000)
    usual = not (0.025 <= t.rate() <= 0.075) or t.failed > 0
    use = d
    if design == "k-sample":                      # these reference functions take exactly three groups
        use = sc.Design(d.name, d.null, {**d.axes, "groups": sc.Axis((3,), 3)}, d.generate, d.permute, d.effects)
    r = sc.crash_test(fn, use, sims=12000, workers=1, witness=False, where=False, seed=3,
                      assumes=("normal",) if name in ("t_test", "welch", "paired_t", "pearson", "anova", "slope_test", "brown_forsythe") else ())
    how = ("blind" if r.blind else "false alarms" if r.findings else "inconsistent" if r.serious_broken
           else "overcautious" if r.overcautious else "no answer" if r.failures and "outside" in r.failures[2]
           else "")
    return {"name": name, "edit": label, "equivalent": False, "changed": diff / max(tried, 1), "flips": flips / max(tried, 1), "usual": usual,
            "usual_rate": t.rate(), "statcrash": bool(how), "how": how}


if __name__ == "__main__":
    jobs = mutants()
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(judge, jobs))
    Path(__file__).with_name(f"planted_bugs_{SET}.json").write_text(json.dumps(res, indent=1))
    real = [r for r in res if not r["equivalent"]]
    print(f"{len(res)} edits, {len(real)} change the answer")
    for title, group in (("all", real), ("change the 5% verdict in over 2% of null data sets", [r for r in real if r["flips"] > 0.02]),
                         ("change it in 2% or fewer", [r for r in real if r["flips"] <= 0.02])):
        print(f"{title}: {len(group)} bugs; usual check noticed {sum(r['usual'] for r in group)}, "
              f"statcrash noticed {sum(r['statcrash'] for r in group)}, "
              f"usual only {sum(r['usual'] and not r['statcrash'] for r in group)}")
    for r in sorted(real, key=lambda r: -r["flips"]):
        if not r["statcrash"] and (r["flips"] > 0.02 or r["usual"]):
            print(f"  missed {r['name']} {r['edit']}; flips {r['flips']:.1%}", "| usual check noticed" if r["usual"] else "")
