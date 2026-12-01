#!/usr/bin/env python
"""The digit memory: the selection of omega and c (Appendix E.2) and the held-out results of
the main text (fig:hopfield-retrieval, right) and Appendix E.2.

    python scripts/hopfield_digits.py <stage> [<stage> ...] [--workers N] [--records DIR]
                                      [--out DIR] [--seeds N]

Runs (resumable; JSONLs in --out, default out/hopfield_digits/):
    rank     every (omega, c) cell of the grid on the rank band (support/hopfield/selection.py)
    screen   the shortlist on the screen band, with the 10x continuation on its first ten draws
    heldout  the central unit at the selected constants on the 30 held-out draws, every level
             (support/hopfield/heldout.py)

From records (--records DIR, default data/hopfield/digits/, the shipped records):
    report   the rule's verdict on every shortlisted cell and the pick, then every held-out
             number the paper quotes -> out/hopfield_digits/report.md
    figures  fig_hopfield_recall -> figures/

Verification (minutes):
    check    re-run two rank records, one screen record with its 10x continuation, and held-out
             draw 59200 in full; every recorded field must equal the shipped record

--seeds N truncates every band to its first N draws: a smoke test, not a result.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from support import harness as H                       # noqa: E402
from support.hopfield import heldout as HO             # noqa: E402
from support.hopfield import patterns, protocol        # noqa: E402
from support.hopfield import selection as SEL          # noqa: E402

DATA = ROOT / "data" / "hopfield" / "digits"
OUT = ROOT / "out" / "hopfield_digits"


def records(rdir, name):
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def omega_c(cell):
    return f"({SEL.S * cell['kappa']:g}, {cell['capf']:g})"


# ------------------------------------------------------------------------------- runs

def rank(args):
    draws = SEL.BANDS["rank"][:args.seeds]
    jobs = [SEL.job(c, k, d, "rank") for c in SEL.cells() for k in SEL.LEVELS for d in draws]
    H.run(jobs, "rank", args.workers, args.out / "selection.jsonl", key=SEL.key, fn=SEL.run_one)


def screen(args):
    have = records(args.out, "selection")
    short = SEL.shortlist(have)
    print("shortlist (omega, c):", ", ".join(omega_c(c) for c in short))
    draws = SEL.BANDS["screen"][:args.seeds]
    jobs = [SEL.job(c, k, d, "screen") for c in short for k in SEL.LEVELS for d in draws]
    H.run(jobs, "screen", args.workers, args.out / "selection.jsonl", key=SEL.key,
          fn=SEL.run_one)


def heldout(args):
    draws = protocol.DRAWS[:args.seeds]
    H.run(list(draws), "held-out draws", args.workers, args.out / "heldout.jsonl",
          key=lambda d: f"heldout|d{d}", fn=HO.run_draw, progress=5)


# ----------------------------------------------------------------------------- report

def select(have):
    """(shortlist, the rule's rows, the pick) from selection records."""
    short = SEL.shortlist(have)
    rows, pick = SEL.judge(have, short)
    return short, rows, pick


def numbers(rows):
    """Every held-out number the paper quotes, from per-draw records."""
    st = HO.statistics(rows)
    L = protocol.LEVELS
    gap = {m: st[m]["nn"]["mean"] - st[m]["heat"]["mean"] for m in L}
    resolved = [m for m in L if st[m]["diff_nn"]["p"] < 0.05
                and st[m]["diff_nn"]["losses"] > st[m]["diff_nn"]["wins"]]
    cues = len(rows) * protocol.B * len(L)
    X = patterns.digits()
    return dict(
        stats=st, gap=gap, max_gap=max(gap.values()), below=all(g >= 0 for g in gap.values()),
        nearest_resolved=resolved,
        projection={m: st[m]["projection"]["mean"] for m in L},
        hebbian_max=max(st[m]["hebbian"]["mean"] for m in L),
        hebbian_fixed=patterns.stored_as_fixed_points(patterns.hebbian(X), X),
        projection_fixed=patterns.stored_as_fixed_points(patterns.projection(X), X),
        committed={m: st[m]["committed"]["mean"] for m in L},
        committed_other=sum(st[m]["committed_other"] for m in L),
        last=max(st[m]["last"] for m in L),
        changed10=sum(st[m]["changed10_cues"] for m in L), cues=cues)


def report(args):
    sel = records(args.records, "selection")
    short, rule_rows, pick = select(sel)
    md = ["# The digit memory", "", "## Selection of (omega, c) (Appendix E.2)", "",
          "Rank band (draws 59000-59004), mean recall over 4 / 7 / 10 flips, every cell:", "",
          "| omega, c | mean recall | certified at 4 / 7 | shortlisted |", "|---|---|---|---|"]
    for sc, cell, s in SEL.ranked(sel, "rank"):
        md.append(f"| {omega_c(cell)} | {sc:.4f} | {s[4]['cert']:.3f} / {s[7]['cert']:.3f} | "
                  f"{'yes' if cell in short else ''} |")
    md += ["", "Screen band (draws 59100-59129), the shortlist under the rule:", "",
           "| omega, c | recalled of 9000 | one past the cap at 4 / 7 (of 3000) | worst changed "
           "at 4 / 7 / 10 | valid |", "|---|---|---|---|---|"]
    for r in rule_rows:
        c = r["counts"]
        md.append(f"| {omega_c(r['cell'])} | {c['score']} | {c[4]['one']} / {c[7]['one']} | "
                  + " / ".join(f"{c[k]['changed']:.2f}" for k in SEL.LEVELS) + " | "
                  + ("yes" if r["valid"] else "no: " + "; ".join(r["why"])) + " |")
    md += ["", f"**Pick: (omega, c) = {omega_c(pick) if pick else None}**", ""]

    rows = list(records(args.records, "heldout").values())
    n = numbers(rows)
    st = n["stats"]
    md += ["## Held-out recall (main text, fig:hopfield-retrieval; Appendix E.2)", "",
           f"{len(rows)} draws x 100 cues per level. Mean [10th, 90th percentile] across draws.", "",
           "| flipped | sheaf | nearest | nearest (strict) | MAP | projection | Hebbian | "
           "sheaf - nearest (wins / losses / ties, p) | committed |",
           "|---|---|---|---|---|---|---|---|---|"]
    for m in protocol.LEVELS:
        s, d = st[m], st[m]["diff_nn"]
        md.append(f"| {m} | {s['heat']['mean']:.4f} [{s['heat']['p10']:.2f}, {s['heat']['p90']:.2f}] "
                  f"| {s['nn']['mean']:.4f} | {s['nn_strict']['mean']:.4f} | {s['map']['mean']:.4f} "
                  f"| {s['projection']['mean']:.4f} | {s['hebbian']['mean']:.4f} "
                  f"| {d['mean']:+.4f} ({d['wins']} / {d['losses']} / {d['ties']}, p {d['p']:.2g}) "
                  f"| {s['committed']['mean']:.4f} |")
    md += ["",
           f"- Largest gap below the nearest-pattern decoder: {n['max_gap']:.4f} "
           f"(at {max(n['gap'], key=n['gap'].get)} flips); the sheaf is at or below it at every "
           f"level: {n['below']}.",
           f"- Nearest recalls more cues than the sheaf, resolved (p < 0.05): at "
           f"{', '.join(map(str, n['nearest_resolved']))} flipped pixels.",
           f"- Projection rule: {n['projection'][1]:.4f} at one flip, {n['projection'][10]:.4f} "
           f"at ten; stored patterns that are fixed points: {n['projection_fixed']} of 10.",
           f"- Hebbian rule: stored patterns that are fixed points: {n['hebbian_fixed']} of 10; "
           f"largest recall at any level {n['hebbian_max']:.4f}.",
           "- Committed share at 4 / 7 / 10 flips: " + " / ".join(
               f"{n['committed'][m]:.3f}" for m in (4, 7, 10))
           + f"; committed cues on another coordinate: {n['committed_other']}.",
           f"- Last phase-2 step at which any read-out changes: {n['last']}.",
           f"- Read-outs changed when phase 2 runs ten times longer: {n['changed10']} of "
           f"{n['cues']} ({n['changed10'] / n['cues']:.1e})."]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n-> {args.out / 'report.md'}")
    return pick, n


def figures(args):
    from support.hopfield import figures as F
    rows = list(records(args.records, "heldout").values())
    st = HO.statistics(rows)
    summary = {new: {m: st[m][old] for m in protocol.LEVELS}
               for new, old in (("sheaf", "heat"), ("nn", "nn"), ("map", "map"),
                                ("projection", "projection"))}
    F.recall(summary)
    print("-> figures/fig_hopfield_recall")


# ------------------------------------------------------------------------------ check

def check(args):
    work = args.out / "check"
    work.mkdir(parents=True, exist_ok=True)
    shipped_sel = records(args.records, "selection")
    shipped_held = records(args.records, "heldout")
    jobs = [SEL.job(dict(kappa=0.25, capf=0.35), 4, 59000, "rank"),
            SEL.job(dict(kappa=0.125, capf=0.2), 7, 59003, "rank"),
            SEL.job(dict(kappa=0.25, capf=0.35), 7, 59100, "screen")]
    have = H.run(jobs, "check: selection", args.workers, work / "selection.jsonl",
                 key=SEL.key, fn=SEL.run_one)
    bad = 0
    for j in jobs:
        new, old = have[SEL.key(j)], shipped_sel[SEL.key(j)]
        diff = [f for f in SEL.COMPARE if new.get(f) != old.get(f)]
        bad += bool(diff)
        print(f"  {SEL.key(j):48s} {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
    draw = protocol.DRAWS[0]
    have = H.run([draw], "check: held-out draw", 1, work / "heldout.jsonl",
                 key=lambda d: f"heldout|d{d}", fn=HO.run_draw)
    new, old = HO.levels(have[f"heldout|d{draw}"]), HO.levels(shipped_held[f"heldout|d{draw}"])
    diff = [(m, f) for m in protocol.LEVELS for f in old[m] if new[m][f] != old[m][f]]
    bad += bool(diff)
    print(f"  held-out draw {draw}, 10 levels x {len(old[1])} fields: "
          f"{'identical' if not diff else 'DIFFERS ' + str(diff[:5])}")
    print(f"CHECK {'PASSED' if not bad else 'FAILED'}")
    return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--seeds", type=int, default=None)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    ok = True
    for stage in args.stages:
        if stage == "rank":
            rank(args)
        elif stage == "screen":
            screen(args)
        elif stage == "heldout":
            heldout(args)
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
