#!/usr/bin/env python
"""Appendix E.5, the window sheaf: tilings it never stored, recalled by gluing windows.

    python scripts/hopfield_windows.py <stage> [...] [--workers N] [--records DIR] [--out DIR]

    rank     both arms (window sheaf, central unit) on the omega ladder 0.375-6 (doubling),
             libraries 62000-62004, 100 cues per split and level at 2/4/6/8 flips (cue
             generator [draw, 7]) -> --out/rank.jsonl
    heldout  each arm at its pick, and the per-window decoder, on libraries 62200-62229,
             100 cues per split and level at 1-10 flips (cue generator [draw, 17])
             -> --out/heldout.jsonl. Refuses if a pick sits at the ladder's edge.
    report   the picks and recall per level on stored and never-stored tilings, with sign
             tests by library -> out/hopfield_windows/report.md
    figures  fig_hopfield_windows_recall -> figures/
    check    re-run the two picked rank cells on library 62000 and the three held-out arms on
             library 62200; every recall must equal the shipped record

THE PICK. Each arm takes the omega with the best mean recall over the five rank libraries
and the four levels, on the split it is meant for: never-stored tilings for the window
sheaf, stored tilings for the central unit (whose never-stored recall is ~0 whatever omega
is).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402

from support import harness as H                     # noqa: E402
from support.hopfield import window as Wm            # noqa: E402

DATA = ROOT / "data" / "hopfield" / "windows"
OUT = ROOT / "out" / "hopfield_windows"
RANK = tuple(range(62000, 62005))
REPORT = tuple(range(62200, 62230))
OMEGAS = (0.375, 0.75, 1.5, 3.0, 6.0)
RANK_LEVELS, LEVELS = (2, 4, 6, 8), tuple(range(1, 11))
ARMS = ("window", "central")
SPLIT = {"window": "heldout", "central": "seen"}


def records(rdir, name):
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def rank_job(arm, omega, draw):
    return dict(stage="rank", arm=arm, omega=omega, draw=draw, levels=list(RANK_LEVELS), tag=7)


def held_job(arm, omega, draw):
    return dict(stage="heldout", arm=arm, omega=omega, draw=draw, levels=list(LEVELS), tag=17)


def pick(have, arm):
    """(omega, {omega: score}) on the rank records of `arm`."""
    scores = {}
    for w in OMEGAS:
        recs = [have.get(Wm.key(rank_job(arm, w, d))) for d in RANK]
        if any(r is None for r in recs):
            return None, scores
        scores[w] = float(np.mean([np.mean([r["recall"][SPLIT[arm]][str(k)] for k in RANK_LEVELS])
                                   for r in recs]))
    return max(scores, key=scores.get), scores


def picks(have):
    out = {}
    for arm in ARMS:
        w, scores = pick(have, arm)
        if w is None:
            sys.exit(f"{arm}: the rank ladder is incomplete -- run `rank`")
        if w in (OMEGAS[0], OMEGAS[-1]):
            sys.exit(f"{arm}: pick {w} is at the ladder's edge; extend the ladder first")
        out[arm] = w
    return out


def heldout_jobs(p):
    return [held_job(a, w, d) for a, w in list(p.items()) + [("decoder", 0.0)]
            for d in REPORT]


def per_draw(have, p):
    """{"<arm>|<split>": {level: [recall per library]}}."""
    out = {}
    for arm, w in list(p.items()) + [("decoder", 0.0)]:
        for split in ("seen", "heldout"):
            out[f"{arm}|{split}"] = {k: [have[Wm.key(held_job(arm, w, d))]["recall"][split][str(k)]
                                         for d in REPORT] for k in LEVELS}
    return out


def report(args):
    p = picks(records(args.records, "rank"))
    d = per_draw(records(args.records, "heldout"), p)
    lines = ["# The window sheaf on the tilings (30 libraries, 100 cues per split and level)", "",
             f"Picks: window sheaf omega {p['window']:g}, central unit omega {p['central']:g}.", "",
             "| flipped | window, never stored | window, stored | central, stored | "
             "central, never stored | decoder, never stored |", "|---|---|---|---|---|---|"]
    cols = ("window|heldout", "window|seen", "central|seen", "central|heldout", "decoder|heldout")
    for k in LEVELS:
        lines.append(f"| {k} | " + " | ".join(f"{np.mean(d[c][k]):.3f}" for c in cols) + " |")
    lines.append("")
    for a, b in (("window|seen", "central|seen"), ("window|heldout", "decoder|heldout")):
        tests = []
        for k in LEVELS:
            dv = [x - y for x, y in zip(d[a][k], d[b][k])]
            pv, w, l_ = H.sign_test(dv)
            tests.append(f"{k}: {np.mean(dv):+.4f} ({w}/{l_}, p {pv:.2g})")
        lines.append(f"- {a} - {b} by library: " + "; ".join(tests))
    print("\n".join(lines))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    return p, d


def figures(args):
    from support.hopfield import e5_figures as F
    p = picks(records(args.records, "rank"))
    F.windows(per_draw(records(args.records, "heldout"), p))
    print("-> figures/fig_hopfield_windows_recall")


def check(args):
    work = args.out / "check"
    work.mkdir(parents=True, exist_ok=True)
    rank, held = records(args.records, "rank"), records(args.records, "heldout")
    p = picks(rank)
    js = [rank_job(a, p[a], RANK[0]) for a in ARMS] + \
         [held_job(a, w, REPORT[0]) for a, w in list(p.items()) + [("decoder", 0.0)]]
    have = H.run(js, "check", args.workers, work / "check.jsonl", key=Wm.key, fn=Wm.run_job)
    ok = True
    for j in js:
        old = (rank if j["stage"] == "rank" else held)[Wm.key(j)]
        same = have[Wm.key(j)]["recall"] == old["recall"]
        ok &= same
        print(f"  {Wm.key(j)}: {'identical' if same else 'DIFFERS'}")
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
        if stage == "rank":
            args.out.mkdir(parents=True, exist_ok=True)
            js = [rank_job(a, w, d) for a in ARMS for w in OMEGAS for d in RANK]
            H.run(js, "rank", args.workers, args.out / "rank.jsonl", key=Wm.key, fn=Wm.run_job)
        elif stage == "heldout":
            args.out.mkdir(parents=True, exist_ok=True)
            p = picks(records(args.out, "rank"))
            H.run(heldout_jobs(p), "heldout", args.workers, args.out / "heldout.jsonl",
                  key=Wm.key, fn=Wm.run_job)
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
