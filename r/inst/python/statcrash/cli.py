"""Command line: ``statcrash scipy.stats:mannwhitneyu`` or ``statcrash scipy.stats --scan``."""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from .api import crash_test, scan
from .designs import DESIGNS
from .report import verdict


def main(argv=None):
    ap = argparse.ArgumentParser(prog="statcrash", description=__doc__)
    ap.add_argument("target", help="module:function, or a module with --scan")
    ap.add_argument("--scan", action="store_true", help="test every function in the module that gives a p-value")
    ap.add_argument("--design", choices=list(DESIGNS), help="what the function tests (default: work it out)")
    ap.add_argument("--assumes", nargs="*", default=[], choices=["normal", "continuous"])
    ap.add_argument("--handles", nargs="*", default=[], choices=["memory", "season"])
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--max-n", type=int, default=200)
    ap.add_argument("--sims", type=int, help="total simulations (default: about --seconds of work)")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", metavar="FILE", help="also write the full result to FILE")
    a = ap.parse_args(argv)
    sys.path.insert(0, "")
    mod, _, fn = a.target.partition(":")
    module = importlib.import_module(mod)
    kw = dict(assumes=tuple(a.assumes), handles=tuple(a.handles), min_n=a.min_n, max_n=a.max_n,
              sims=a.sims, seed=a.seed)
    if a.seconds:
        kw["seconds"] = a.seconds
    if a.scan:
        reps = scan(module, progress=lambda n, r: print(
            f"{n:32s} {verdict(r) if hasattr(r, 'findings') else 'could not be tested: ' + str(r)[:60]}",
            flush=True), **kw)
        for r in reps.values():
            if not r.ok:
                print("\n" + r.text())
    else:
        if not fn:
            ap.error("give module:function, or add --scan")
        obj = module
        for part in fn.split("."):
            obj = getattr(obj, part)
        r = crash_test(obj, a.design, name=a.target, **kw)
        print(r.text())
        reps = {fn: r}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({k: r.to_dict() for k, r in reps.items()}, f, indent=1, default=float)
    return 0 if all(r.ok for r in reps.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
