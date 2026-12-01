#!/usr/bin/env python
"""Appendix E.5, the fixed-stalk sheaf: its selection at P = 128, its recall at every P, the
claims about its storage, and fig_hopfield_fixed_capacity.

    python scripts/hopfield_fixed.py <stage> [<stage> ...] [--records DIR] [--out DIR]
                                     [--central PATH] [--workers N]

Runs (resumable, JSONL in --out, default out/hopfield_fixed/):
    select    P = 128, N = 25, 5 flips. Every candidate cell (data/hopfield/fixed/candidates.json:
              the pilot's centres, their ladders and every extension) on the 5 rank draws
              59000-59004, ranked by mean recall (ties: the smaller omega, then the smaller
              theta); validity checked best first, until 3 cells pass: every run finite,
              lr L_end < 2, at most 5 of 100 read-outs change on the worst rank draw when
              phase 2 runs 18 000 more steps, recall above 0; those 3 on the 30 screen draws
              59100-59129, re-ranked the same way. The best is the pick.
    heldout   the pick's constants at P = 16 ... 1024 on the 30 held-out draws 59200-59229,
              each with the ten-times-longer phase 2
    storage   the smallest singular value and condition number of G on every library the
              sheaf ran on (rank and screen draws at P = 128, held-out draws at every P)

From records (--records, default data/hopfield/fixed/):
    report    the selection replayed, recall at every P beside the central unit and the
              nearest-pattern decoder (paired sign tests by draw), the share of read-outs the
              longer phase 2 changes, the hidden units per map -> out/hopfield_fixed/report.md
    figures   fig_hopfield_fixed_capacity (the central unit's curve from --central, default
              data/hopfield/capacity/summary.json)
    check     re-run three records (the pick on a rank and a screen draw at P = 128, the
              single setting at P = 64 on draw 59200 with the continuation) and compare every
              field with the shipped ones; replay the selection; G at P = 16 ... 128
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

DATA = ROOT / "data" / "hopfield" / "fixed"
OUT = ROOT / "out" / "hopfield_fixed"
CENTRAL = ROOT / "data" / "hopfield" / "capacity" / "summary.json"


def records(rdir, name):
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def candidates():
    return [FX.dense_cell(**c) for c in json.loads((DATA / "candidates.json").read_text())]


def _run(jobs, label, args, name):
    args.out.mkdir(parents=True, exist_ok=True)
    return H.run(jobs, label, args.workers, args.out / f"{name}.jsonl",
                 key=lambda j: j["key"], fn=FX.run_one)


# ------------------------------------------------------------------------------ runs

def select(args):
    cands = candidates()
    have = _run([FX.job(c, 128, d) for c in cands for d in FX.RANK], "rank P 128", args,
                "selection")
    rows = FX.ranked(cands, have, 128, FX.RANK, cont=False)
    passed = []
    for _, _, cell in rows:
        have = _run([FX.job(cell, 128, d, cont=True) for d in FX.RANK], "validity", args,
                    "selection")
        if FX.valid(have, cell, 128):
            passed.append(cell)
        if len(passed) == 3:
            break
    have = _run([FX.job(c, 128, d) for c in passed for d in FX.SCREEN], "screen P 128", args,
                "selection")
    _, screened, srows, pk = FX.select(cands, have)
    print_selection(rows, screened, srows, pk)
    return pk


def heldout(args):
    _run([FX.job(FX.SINGLE, P, d, cont=True) for P in FX.PS for d in FX.HELDOUT],
         "held-out, the single setting", args, "heldout")


def storage(args):
    rows = {}
    libs = [(128, d) for d in FX.RANK + FX.SCREEN] + [(P, d) for P in FX.PS for d in FX.HELDOUT]
    for P, d in libs:
        smin, cond = FX.storage_stats(FX.library(P, d))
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

def print_selection(rows, screened, srows, pk):
    print("rank band (best 5):")
    for mean, _, cell in rows[:5]:
        print(f"  {mean:.4f}  {_cell(cell)}")
    print("screen band:")
    for mean, _, cell in srows:
        print(f"  {mean:.4f}  {_cell(cell)}")
    print(f"pick: {_cell(pk) if pk else None}")


def _cell(c):
    keys = ("g", "theta", "rho", "lam", "omega", "zeta1", "cap", "kappa", "box")
    return ", ".join(f"{k} {c[k]}" for k in keys if k in c and (c[k] or k in ("theta", "rho")))


def held_out(rdir, central_path):
    """Per P: the single setting's recall per draw, the continuation's changed shares, and
    the central unit's and nearest pattern's recall on the same draws."""
    have = records(rdir, "heldout")
    cap = json.loads(pathlib.Path(central_path).read_text())["cells"]
    out = {}
    for P in FX.PS:
        rec, cont = {}, {}
        for r in have.values():
            if r["P"] != P:
                continue
            rec[r["draw"]] = (r["recall"], r["ends"])
            if r["cont"]:
                cont[r["draw"]] = (r["changed"], r["changed_n"], r.get("finite_cont", True))
        draws = sorted(rec)
        changed = [cont[d][0] for d in sorted(cont)]
        share = sum(changed) / len(changed)
        pd = cap[f"n25|capwall|{P}"]["per_draw"]
        out[P] = dict(draws=draws, recall=[rec[d][0] for d in draws],
                      ends=[rec[d][1] for d in draws], changed_share=share,
                      worst=max(cont[d][1] for d in cont),
                      valid=share <= 0.05 and all(cont[d][2] for d in cont),
                      central=pd["recall"], nearest=pd["nn"])
    return out


def report(args, quiet=False):
    from support.hopfield.fixed_figures import stat
    lines = ["# The fixed-stalk sheaf (Appendix E.5)", ""]
    sel = records(args.records, "selection")
    rows, screened, srows, pk = FX.select(candidates(), sel)
    lines += ["## Selection at P = 128 (replayed from the records)", ""]
    lines += [f"- rank band, best: {rows[0][0]:.4f} at {_cell(rows[0][2])}",
              "- screened (the 3 best valid cells): " + "; ".join(
                  f"{m:.4f} at lam {c['lam']}" for m, _, c in srows),
              f"- pick: {_cell(pk)} -- the single setting: {pk == FX.dense_cell(**FX.SINGLE)}", ""]
    ho = held_out(args.records, args.central)
    lines += ["## Held-out recall (draws 59200-59229, 5 flips)", "",
              "| P | fixed stalks [10th, 90th] | central unit | fixed - central (wins/losses, p) "
              "| nearest | 10x changed share (worst draw of 100) | settled |", "|---|---|---|---|---|---|---|"]
    for P, r in ho.items():
        s = stat(r["recall"])
        diff = [a - b for a, b in zip(r["recall"], r["central"])]
        p, w, l_ = H.sign_test(diff)
        lines.append(f"| {P} | {s['mean']:.3f} [{s['p10']:.3f}, {s['p90']:.3f}] | "
                     f"{stat(r['central'])['mean']:.3f} | {sum(diff) / len(diff):+.4f} ({w}/{l_}, "
                     f"p {p:.2g}) | {stat(r['nearest'])['mean']:.3f} | {r['changed_share']:.4f} "
                     f"({r['worst']}) | {'yes' if r['valid'] else 'NO'} |")
    mem = FX.make(FX.library(16, FX.HELDOUT[0]), FX.SINGLE)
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
    from support.hopfield import fixed_figures as F
    ho = held_out(args.records, args.central)
    F.capacity({P: F.stat(r["central"]) for P, r in ho.items()},
               {P: F.stat(r["recall"]) for P, r in ho.items()},
               {P: F.stat(r["nearest"]) for P, r in ho.items()},
               {P: r["valid"] for P, r in ho.items()})
    print("-> figures/fig_hopfield_fixed_capacity.{pdf,png}")


def check(args):
    ok = True
    sel = records(args.records, "selection")
    held = records(args.records, "heldout")
    _, _, _, pk = FX.select(candidates(), sel)
    same = pk == FX.dense_cell(**FX.SINGLE)
    print(f"selection replayed from the records lands on the single setting: {same}")
    ok &= same
    jobs = [(FX.job(pk, 128, FX.RANK[0]), sel), (FX.job(pk, 128, FX.SCREEN[0]), sel),
            (FX.job(FX.SINGLE, 64, FX.HELDOUT[0], cont=True), held)]
    for j, shipped in jobs:
        new, old = FX.run_one(j), shipped[j["key"]]
        diff = [k for k in old if k != "seconds" and new.get(k) != old[k]]
        print(f"  {j['key'][:60]}...  {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}"
              f"  ({new['seconds']:.0f}s)")
        ok &= not diff
    for P in (16, 32, 64, 128):
        smin = min(FX.storage_stats(FX.library(P, d))[0] for d in FX.HELDOUT)
        print(f"  G at P = {P}: smallest singular value over the held-out libraries {smin:.4f}")
        ok &= smin > 0
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--central", type=pathlib.Path, default=CENTRAL)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for stage in args.stages:
        if stage == "check":
            ok &= check(args)
        else:
            {"select": select, "heldout": heldout, "storage": storage, "report": report,
             "figures": figures}[stage](args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
