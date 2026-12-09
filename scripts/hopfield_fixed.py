#!/usr/bin/env python
"""Appendix E.5, the fixed-stalk sheaf: its selection at P = 128, its recall at every P, the
claims about its storage, and fig_hopfield_fixed_capacity.

    python scripts/hopfield_fixed.py <stage> [<stage> ...] [--records DIR] [--out DIR]
                                     [--central PATH] [--workers N]

Retrieval: the hub from 1e-6 N(0, I) (seed 500000 + draw), phase 1 with the pixels pinned,
phase 2 with every vertex free but the anchor, gd at lr 0.02, 2000 + 2000 steps; read-out
sgn x with sgn 0 = +1. Libraries and cues are the capacity experiments' (N = 25, 5 flips).

Runs (resumable, JSONL in --out, default out/hopfield_fixed/):
    select    P = 128. The 45 cells of data/hopfield/fixed/candidates.json on the 5 rank draws
              59000-59004, ranked by mean recall (ties: the smaller omega, then the smaller
              theta); validity checked best first, until 3 cells pass: every run finite,
              lr L_end < 2, at most 5 of 100 read-outs change on the worst rank draw when
              phase 2 runs 18 000 more steps, recall above 0; those 3 on the 30 screen draws
              59100-59129, re-ranked the same way. The best is the pick.
    heldout   the pick (FX.SINGLE; report and check confirm it) at P = 16 ... 1024 on the 30
              held-out draws 59200-59229, each with the ten-times-longer phase 2
    storage   the smallest singular value and condition number of G on every library the
              sheaf ran on (rank and screen draws at P = 128, held-out draws at every P)

From records (--records, default data/hopfield/fixed/):
    report    the selection replayed, recall at every P beside the central unit and the
              nearest-pattern decoder (paired sign tests by draw), the share of read-outs the
              longer phase 2 changes, the hidden units per map -> out/hopfield_fixed/report.md
    figures   fig_hopfield_fixed_capacity (the central unit's curve from --central, default
              data/hopfield/capacity/summary.json)
    check     re-run three records (the pick on a rank and a screen draw at P = 128, the
              pick at P = 64 on draw 59200 with the continuation) and compare every stored
              field; replay the selection; G at P = 16 ... 128
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from support import harness as H                       # noqa: E402
from support.hopfield import fixed as FX               # noqa: E402
from support.hopfield.capacity import library          # noqa: E402
from support.hopfield.protocol import spread           # noqa: E402

DATA = ROOT / "data" / "hopfield" / "fixed"
OUT = ROOT / "out" / "hopfield_fixed"
CENTRAL = ROOT / "data" / "hopfield" / "capacity" / "summary.json"


def candidates():
    return [FX.dense_cell(**c) for c in json.loads((DATA / "candidates.json").read_text())]


def _run(jobs, label, args, name):
    args.out.mkdir(parents=True, exist_ok=True)
    return H.run(jobs, label, args.workers, args.out / f"{name}.jsonl",
                 key=lambda j: j["key"], fn=FX.run_one)


# ------------------------------------------------------------------------------ runs

def select(args):
    cands = candidates()
    have = H.records(args.out, "selection")
    while True:
        rows, _, srows, pk, need = FX.select(cands, have)
        if not need:
            break
        have = _run(need, "selection at P 128", args, "selection")
    print_selection(rows, srows, pk)
    return pk


def heldout(args):
    _run([FX.job(FX.SINGLE, P, d, cont=True) for P in FX.PS for d in FX.HELDOUT],
         "held-out, the single setting", args, "heldout")


def storage(args):
    rows = {}
    libs = [(128, d) for d in FX.RANK + FX.SCREEN] + [(P, d) for P in FX.PS for d in FX.HELDOUT]
    for P, d in libs:
        smin, cond = FX.storage_stats(library(P, d))
        r = rows.setdefault(P, dict(libraries=0, smallest=float("inf"), largest_cond=0.0))
        r["libraries"] += 1
        r["smallest"] = min(r["smallest"], smin)
        r["largest_cond"] = max(r["largest_cond"], cond)
    for P, r in sorted(rows.items()):
        print(f"P {P:5d}: smallest singular value of G {r['smallest']:.4f} over {r['libraries']} "
              f"libraries, largest cond(G) {r['largest_cond']:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "storage.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"-> {args.out / 'storage.json'}")
    return rows


# ----------------------------------------------------------------------- from records

def print_selection(rows, srows, pk):
    print("rank band (best 5):")
    for mean, cell in rows[:5]:
        print(f"  {mean:.4f}  {_cell(cell)}")
    print("screen band:")
    for mean, cell in srows:
        print(f"  {mean:.4f}  {_cell(cell)}")
    print(f"pick: {_cell(pk) if pk else None}")


def _cell(c):
    keys = ("g", "theta", "rho", "lam", "omega", "zeta1", "cap", "kappa", "box")
    return ", ".join(f"{k} {c[k]}" for k in keys if k in c and (c[k] or k in ("theta", "rho")))


def held_out(rdir, central_path):
    """Per P: the single setting's recall per draw, the share of read-outs the continuation
    of phase 2 changes, and the central unit's and nearest pattern's recall on the same
    draws."""
    have = list(H.records(rdir, "heldout").values())
    cap = json.loads(pathlib.Path(central_path).read_text())["cells"]
    out = {}
    for P in FX.PS:
        rs = sorted((r for r in have if r["P"] == P), key=lambda r: r["draw"])
        share = sum(r["changed"] for r in rs) / len(rs)
        pd = cap[f"n25|capwall|{P}"]["per_draw"]
        out[P] = dict(recall=[r["recall"] for r in rs], changed_share=share,
                      worst=max(r["changed_n"] for r in rs),
                      valid=share <= 0.05 and all(r["finite_cont"] for r in rs),
                      central=pd["recall"], nearest=pd["nn"])
    return out


def report(args, quiet=False):
    lines = ["# The fixed-stalk sheaf (Appendix E.5)", ""]
    sel = H.records(args.records, "selection")
    rows, _, srows, pk, _ = FX.select(candidates(), sel)
    lines += ["## Selection at P = 128 (replayed from the records)", ""]
    lines += [f"- rank band, best: {rows[0][0]:.4f} at {_cell(rows[0][1])}",
              "- screened (the 3 best valid cells): " + "; ".join(
                  f"{m:.4f} at lam {c['lam']}" for m, c in srows),
              f"- pick: {_cell(pk)} -- the single setting: {pk == FX.SINGLE}", ""]
    ho = held_out(args.records, args.central)
    lines += ["## Held-out recall (draws 59200-59229, 5 flips)", "",
              "| P | fixed stalks [10th, 90th] | central unit | fixed - central (wins/losses, p) "
              "| nearest | 10x changed share (worst draw of 100) | settled |", "|---|---|---|---|---|---|---|"]
    for P, r in ho.items():
        s = spread(r["recall"])
        diff = [a - b for a, b in zip(r["recall"], r["central"])]
        p, w, l_ = H.sign_test(diff)
        lines.append(f"| {P} | {s['mean']:.3f} [{s['p10']:.3f}, {s['p90']:.3f}] | "
                     f"{spread(r['central'])['mean']:.3f} | {sum(diff) / len(diff):+.4f} ({w}/{l_}, "
                     f"p {p:.2g}) | {spread(r['nearest'])['mean']:.3f} | {r['changed_share']:.4f} "
                     f"({r['worst']}) | {'yes' if r['valid'] else 'NO'} |")
    mem = FX.make(library(16, FX.HELDOUT[0]), FX.SINGLE)
    lines += ["", f"- hidden units carrying the store in one hub-side map: {mem.hidden_units()} "
                  f"= 2P at P = 16 (plus one pass-through unit for the glue)"]
    st = args.out / "storage.json"
    if st.exists():
        lines += ["", "## G (from the `storage` stage)", ""]
        for P, r in json.loads(st.read_text()).items():
            lines.append(f"- P {P}: smallest singular value {r['smallest']:.4f} over "
                         f"{r['libraries']} libraries, largest cond {r['largest_cond']:.3f}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))
        print(f"\n-> {args.out / 'report.md'}")
    return pk, ho


def figures(args):
    from support.hopfield import e5_figures as F
    ho = held_out(args.records, args.central)
    F.fixed({s: {P: r[f] for P, r in ho.items()}
             for s, f in (("fixed", "recall"), ("central", "central"), ("nearest", "nearest"))},
            {P: r["valid"] for P, r in ho.items()})
    print("-> figures/fig_hopfield_fixed_capacity.{pdf,png}")


def check(args):
    sel = H.records(args.records, "selection")
    held = H.records(args.records, "heldout")
    pk = FX.select(candidates(), sel)[3]
    ok = pk == FX.SINGLE
    print(f"selection replayed from the records lands on the single setting: {ok}")
    jobs = [(FX.job(pk, 128, FX.RANK[0]), sel), (FX.job(pk, 128, FX.SCREEN[0]), sel),
            (FX.job(FX.SINGLE, 64, FX.HELDOUT[0], cont=True), held)]
    for j, recorded in jobs:
        ok &= H.same(j["key"][:52] + "...", FX.run_one(j), recorded[j["key"]])
    for P in (16, 32, 64, 128):
        smin = min(FX.storage_stats(library(P, d))[0] for d in FX.HELDOUT)
        print(f"  G at P = {P}: smallest singular value over the held-out libraries {smin:.4f}")
        ok &= smin > 0
    print("check PASSED" if ok else "check FAILED")
    return ok


STAGES = {"select": select, "heldout": heldout, "storage": storage, "report": report,
          "figures": figures, "check": check}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--central", type=pathlib.Path, default=CENTRAL)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for stage in args.stages:
        ok &= STAGES[stage](args) is not False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
