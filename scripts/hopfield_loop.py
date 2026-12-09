#!/usr/bin/env python
"""Appendix E.5, the loop sheaf: the winner's-lead gate closed into a cycle, under heat flow.

    python scripts/hopfield_loop.py <stage> [...] [--workers N] [--records DIR] [--out DIR]

    select   the grid rho (0.1, 0.3, 1, 3) x lam (0, 0.05, 0.1, 0.2, 0.4) x mult (0.125, 0.25,
             0.5, 1, 1.8), lr = mult / curvature bound, on the selection draws 59000-59004 at
             4/7/10 flips, 2000 + 2000 steps -> --out/select.jsonl
    heldout  the pick (from --out/select.jsonl) on the 30 held-out draws (59200-59229) at
             1-10 flips, one job per draw, with the 10x check -> --out/heldout.jsonl
    report   the pick replayed from the records, and recall per level against the central
             unit and the nearest-pattern decoder (data/hopfield/digits/) -> report.md
    figures  fig_hopfield_loop_recall -> figures/
    check    re-run the pick on the selection draws (with and without the 10x check) and
             held-out draw 59200; every recall, every changed count and the step must equal
             the records

The rule. A cell is valid when every run is finite, at most 5 of the 100 read-outs of the
worst (selection draw, level) change when phase 2 runs ten times longer (9 x 2000 more gd
steps), and its mean recall is positive. The pick is the valid cell with the best mean
recall over the selection draws and levels, ties to the smaller values in axis order (mult
last); validity is checked lazily, two cells at a time, in descending recall. A pick at an
end of an axis is refused (except lam = 0 and mult = 1.8; see loop.edges): the grid would
have to be extended first.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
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


def _run(jobs, label, args, name):
    return H.run(jobs, label, args.workers, args.out / f"{name}.jsonl", key=Lp.key, fn=Lp.run_job)


def select(args):
    args.out.mkdir(parents=True, exist_ok=True)
    while True:
        r, _, need = Lp.pick(H.records(args.out, "select"))
        if r is not None:
            break
        _run(need, "select", args, "select")
    r = replay(args.out)
    print(f"  pick {r['cell']} (mean selection recall {Lp.score(r):.4f})")


def replay(rdir):
    """The pick from the selection records in rdir (no runs)."""
    r, _, _ = Lp.pick(H.records(rdir, "select"))
    if not r:
        sys.exit("the selection records do not determine a pick")
    if Lp.edges(r["cell"]):
        sys.exit(f"pick {r['cell']} sits at the end of {Lp.edges(r['cell'])}; extend the grid first")
    return r


def heldout_jobs(cell):
    return [dict(stage="heldout", cell=cell, budget="short", cont=True, draws=[d]) for d in DRAWS]


def heldout(args):
    args.out.mkdir(parents=True, exist_ok=True)
    _run(heldout_jobs(replay(args.out)["cell"]), "heldout", args, "heldout")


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
    d, changed = per_draw(H.records(args.records, "heldout"), r["cell"], H.load(DIGITS))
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
    F.loop(per_draw(H.records(args.records, "heldout"), r["cell"], H.load(DIGITS))[0])
    print("-> figures/fig_hopfield_loop_recall")


def check(args):
    work = argparse.Namespace(**{**vars(args), "out": args.out / "check"})
    shutil.rmtree(work.out, ignore_errors=True)
    work.out.mkdir(parents=True)
    recorded = H.records(args.records, "select") | H.records(args.records, "heldout")
    cell = replay(args.records)["cell"]
    js = [Lp.select_job(cell, False), Lp.select_job(cell, True), heldout_jobs(cell)[0]]
    have = _run(js, "check", work, "check")
    ok = all([H.same(Lp.key(j), have[Lp.key(j)], recorded[Lp.key(j)]) for j in js])
    print(f"check {'PASSED' if ok else 'FAILED'}")
    return ok


STAGES = {"select": select, "heldout": heldout, "report": report, "figures": figures,
          "check": check}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args(argv)
    ok = True
    for stage in args.stages:
        ok &= STAGES[stage](args) is not False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
