#!/usr/bin/env python
"""Appendix E.5, the distributed-hub sheaf: recall on the digits with springs along the
pixel grid or along a randomly rewired connected graph with the same degrees.

    python scripts/hopfield_hub.py <stage> [...] [--workers N] [--records DIR] [--out DIR]

    heldout  both arms on the 30 held-out draws (59200-59229, 100 cues at each of 1-10
             flipped pixels), heat flow, at the constants of support/hopfield/local.py; one
             graph per draw for the rewired arm (seed 61100 + draw)       -> --out
    report   recall per level against the central-unit sheaf and the nearest-pattern decoder
             (their per-draw values are the digit records, data/hopfield/digits/); the
             largest |arm - central unit| at 4, 7, 10 flips -> out/hopfield_hub/report.md
    figures  fig_hopfield_hub_recall -> figures/
    check    re-run draw 59200 on both arms; every recorded per-level value and the hub spread
             must equal the shipped record

The constants were not re-selected for this experiment: they are those of the local units
(omega 4.20812 in total, c 0.25, tau 30, s 2.26), chosen earlier under a momentum phase 1.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

from support import harness as H                     # noqa: E402
from support.hopfield import local as L              # noqa: E402
from support.hopfield import protocol                # noqa: E402

DATA = ROOT / "data" / "hopfield" / "hub"
DIGITS = ROOT / "data" / "hopfield" / "digits" / "heldout.jsonl.gz"
OUT = ROOT / "out" / "hopfield_hub"
ARMS = ("grid", "rewire")
DRAWS = protocol.DRAWS
LEVELS = protocol.LEVELS


def records(rdir):
    rdir = pathlib.Path(rdir)
    plain = rdir / "heldout.jsonl"
    return H.load(plain if plain.exists() else rdir / "heldout.jsonl.gz")


def jobs():
    return [dict(arm=a, draw=d) for a in ARMS for d in DRAWS]


def per_draw(have, digits):
    """{series: {level: [value per draw]}} for the figure and the report."""
    out = {"grid": {}, "random": {}, "central": {}, "nearest": {}}
    for m in LEVELS:
        out["grid"][m] = [have[f"heldout|grid|d{d}"]["levels"][str(m)]["recall"] for d in DRAWS]
        out["random"][m] = [have[f"heldout|rewire|d{d}"]["levels"][str(m)]["recall"] for d in DRAWS]
        out["central"][m] = [digits[f"heldout|d{d}"]["levels"][str(m)]["heat"] for d in DRAWS]
        out["nearest"][m] = [digits[f"heldout|d{d}"]["levels"][str(m)]["nn"] for d in DRAWS]
    return out


def report(args):
    d = per_draw(records(args.records), H.load(DIGITS))
    lines = ["# The distributed-hub sheaf on the digits (30 held-out draws)", "",
             "| flipped | central unit | grid springs | random wiring | nearest pattern |",
             "|---|---|---|---|---|"]
    for m in LEVELS:
        lines.append(f"| {m} | " + " | ".join(f"{np.mean(d[s][m]):.4f}"
                                             for s in ("central", "grid", "random", "nearest")) + " |")
    lines.append("")
    gaps = {s: max(abs(np.mean(d[s][m]) - np.mean(d["central"][m])) for m in (4, 7, 10))
            for s in ("grid", "random")}
    for s, g in gaps.items():
        tests = []
        for m in (4, 7, 10):
            p, w, l_ = H.sign_test([a - b for a, b in zip(d[s][m], d["central"][m])])
            tests.append(f"{m}: {w}/{l_}, p {p:.2g}")
        lines.append(f"- {s}: largest |{s} - central unit| at 4, 7, 10 flips {g:.4f} "
                     f"(sign tests by draw {'; '.join(tests)})")
    print("\n".join(lines))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    return gaps


def figures(args):
    from support.hopfield import e5_figures as F
    F.hub(per_draw(records(args.records), H.load(DIGITS)))
    print("-> figures/fig_hopfield_hub_recall")


def check(args):
    work = args.out / "check"
    work.mkdir(parents=True, exist_ok=True)
    shipped = records(args.records)
    js = [dict(arm=a, draw=DRAWS[0]) for a in ARMS]
    have = H.run(js, "check", args.workers, work / "heldout.jsonl", key=L.key, fn=L.run_draw)
    ok = True
    for j in js:
        new, old = have[L.key(j)], shipped[L.key(j)]
        same = new["spread"] == old["spread"] and all(
            new["levels"][m][f] == old["levels"][m][f]
            for m in new["levels"] for f in ("recall", "committed", "absx"))
        ok &= same
        print(f"  {L.key(j)}: {'identical' if same else 'DIFFERS'}")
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
        if stage == "heldout":
            args.out.mkdir(parents=True, exist_ok=True)
            H.run(jobs(), "heldout", args.workers, args.out / "heldout.jsonl", key=L.key,
                  fn=L.run_draw)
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
