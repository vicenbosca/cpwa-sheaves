#!/usr/bin/env python
"""Appendix E.5, the loop sheaf: the winner's-lead gate closed into a cycle, under heat flow.

    python scripts/hopfield_loop.py <stage> [...] [--workers N] [--records DIR] [--out DIR]

    select   the grid rho (0.1, 0.3, 1, 3) x lam (0, 0.05, 0.1, 0.2, 0.4) x mult (0.125, 0.25,
             0.5, 1, 1.8), lr = mult / curvature bound, on the selection draws 59000-59004 at
             4/7/10 flips, 2000 + 2000 steps -> --out/select.jsonl, --out/picks.json
    heldout  the pick on the 30 held-out draws (59200-59229) at 1-10 flips, one job per draw,
             with the 10x check -> --out/heldout.jsonl
    report   the pick replayed from the records, and recall per level against the central
             unit and the nearest-pattern decoder (data/hopfield/digits/) -> report.md
    figures  fig_hopfield_loop_recall -> figures/
    check    re-run the pick on the selection draws (with and without the 10x check) and
             held-out draw 59200; every recall, every changed count and the step must equal
             the shipped records

THE RULE. A cell is VALID when every run is finite, at most 5 of the 100 read-outs of the
worst (selection draw, level) change when phase 2 runs ten times longer (9 x 2000 more gd
steps), and its mean recall is positive. The pick is the valid cell with the best mean
recall over the selection draws and levels, ties to the smaller values in axis order (mult
last); validity is checked lazily, two cells at a time, in descending recall. A pick on a
grid edge adds one rung beyond it, once per axis (lam = 0 is a domain end; mult has no rung
above 1.8), and the rule is applied again on the union. If no cell is valid at 2000 + 2000
steps, the selection is repeated at 20000 + 20000 (the budget clause).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

from support import harness as H                     # noqa: E402
from support.hopfield import loop as Lp              # noqa: E402
from support.hopfield import protocol                # noqa: E402

DATA = ROOT / "data" / "hopfield" / "loop"
DIGITS = ROOT / "data" / "hopfield" / "digits" / "heldout.jsonl.gz"
OUT = ROOT / "out" / "hopfield_loop"
DRAWS, LEVELS = protocol.DRAWS, protocol.LEVELS


def records(rdir, name):
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def _run(jobs, label, args, name):
    return H.run(jobs, label, args.workers, args.out / f"{name}.jsonl", key=Lp.key, fn=Lp.run_job)


def select_budget(args, budget):
    grid, done = {k: list(v) for k, v in Lp.GRID.items()}, set()
    while True:
        cells = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        _run([Lp.select_job(c, budget, False) for c in cells], f"select {budget}", args, "select")
        while True:
            r, checked, need = Lp.pick(records(args.out, "select"), grid, budget)
            if r is not None:
                break
            _run([Lp.select_job(c, budget, True) for c in need], "validate", args, "select")
        if not r:
            return r, grid, checked
        new = Lp.extended_grid(grid, r["cell"], done)
        if new == grid:
            return r, grid, checked
        grid = new


def select(args):
    args.out.mkdir(parents=True, exist_ok=True)
    budget = "short"
    r, grid, checked = select_budget(args, budget)
    if r is False:
        print("  no valid cell at 2000 + 2000 steps: the budget clause")
        budget = "long"
        r, grid, checked = select_budget(args, budget)
    out = dict(cell=r["cell"] if r else None, score=Lp.score(r) if r else None, budget=budget,
               grid=grid, checked=checked)
    (args.out / "picks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"  pick {out['cell']} (mean selection recall {out['score']})")
    return out


def replay(rdir):
    """The pick from the selection records alone (no runs): the grid as shipped."""
    r, checked, need = Lp.pick(records(rdir, "select"), {k: list(v) for k, v in Lp.GRID.items()},
                               "short")
    if not r:
        sys.exit("the selection records do not determine a pick")
    if Lp.extended_grid(Lp.GRID, r["cell"], set()) != {k: list(v) for k, v in Lp.GRID.items()}:
        sys.exit("the pick sits on a grid edge: run `select` to extend")
    return dict(r, cell={a: r["cell"][a] for a in Lp.GRID})      # the grid's axis order


def heldout_jobs(cell, budget="short"):
    return [dict(stage="heldout", cell=cell, budget=budget, cont=True, draws=[d]) for d in DRAWS]


def per_draw(held, cell, digits):
    out = {"loop": {}, "central": {}, "nearest": {}}
    recs = {d: held[Lp.key(j)] for d, j in zip(DRAWS, heldout_jobs(cell))}
    for m in LEVELS:
        out["loop"][m] = [recs[d]["per"][f"{d}|{m}"]["recall"] for d in DRAWS]
        out["central"][m] = [digits[f"heldout|d{d}"]["levels"][str(m)]["heat"] for d in DRAWS]
        out["nearest"][m] = [digits[f"heldout|d{d}"]["levels"][str(m)]["nn"] for d in DRAWS]
    changed = sum(recs[d]["per"][f"{d}|{m}"]["changed"] for d in DRAWS for m in LEVELS)
    return out, changed


def report(args):
    r = replay(args.records)
    d, changed = per_draw(records(args.records, "heldout"), r["cell"], H.load(DIGITS))
    lines = ["# The loop sheaf on the digits (30 held-out draws)", "",
             f"Pick: {r['cell']} (lr {r['lr']:.6g}), mean selection recall {Lp.score(r):.4f}; "
             f"worst selection (draw, level) changes {Lp.worst_changed(r)} of 100 under the "
             f"10x check.", "",
             "| flipped | loop | central unit | nearest pattern |", "|---|---|---|---|"]
    for m in LEVELS:
        lines.append(f"| {m} | " + " | ".join(f"{np.mean(d[s][m]):.4f}"
                                             for s in ("loop", "central", "nearest")) + " |")
    gap = max(abs(np.mean(d["loop"][m]) - np.mean(d["nearest"][m])) for m in (4, 7, 10))
    lines += ["", f"- largest |loop - nearest pattern| at 4, 7, 10 flips: {gap:.4f}",
              f"- held-out read-outs that change when phase 2 runs ten times longer: {changed} "
              f"of {len(DRAWS) * len(LEVELS) * protocol.B}"]
    print("\n".join(lines))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    return r, gap


def figures(args):
    from support.hopfield import e5_figures as F
    r = replay(args.records)
    F.loop(per_draw(records(args.records, "heldout"), r["cell"], H.load(DIGITS))[0])
    print("-> figures/fig_hopfield_loop_recall")


def check(args):
    work = argparse.Namespace(**{**vars(args), "out": args.out / "check"})
    work.out.mkdir(parents=True, exist_ok=True)
    sel, held = records(args.records, "select"), records(args.records, "heldout")
    cell = replay(args.records)["cell"]
    js = [Lp.select_job(cell, "short", False), Lp.select_job(cell, "short", True),
          heldout_jobs(cell)[0]]
    have = _run(js, "check", work, "check")
    ok = True
    for j in js:
        old = (sel if j["stage"] == "select" else held)[Lp.key(j)]
        new = have[Lp.key(j)]
        same = new["per"] == old["per"] and new["lr"] == old["lr"] and new["finite"] == old["finite"]
        ok &= same
        print(f"  {Lp.key(j)}: {'identical' if same else 'DIFFERS'}")
    print(f"CHECK {'PASSED' if ok else 'FAILED'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args(argv)
    ok = True
    for stage in args.stages:
        if stage == "select":
            select(args)
        elif stage == "heldout":
            args.out.mkdir(parents=True, exist_ok=True)
            p = json.loads((args.out / "picks.json").read_text())
            _run(heldout_jobs(p["cell"], p["budget"]), "heldout", args, "heldout")
        elif stage == "report":
            report(args)
        elif stage == "figures":
            figures(args)
        elif stage == "check":
            ok &= check(args)
        else:
            sys.exit(f"unknown stage {stage!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
