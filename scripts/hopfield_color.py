#!/usr/bin/env python
"""Appendix E.5, grayscale and RGB central units: the per-corruption selection of the anchor
constants and fig_hopfield_gray_examples (MNIST and CIFAR-10, P = 10, Gaussian noise
sigma 3.2 and 70% erasure).

    python scripts/hopfield_color.py <stage> [<stage> ...] [--records DIR] [--out DIR]
                                     [--workers N]

The images are downloaded once into data/raw/ (MNIST t10k, the CIFAR-10 test batch) and
checked against their published MD5s.

Cues: 10 of every pattern per draw (seed = draw), 'gaussian' x = xi + sigma N(0, I) or
'erase' round(0.7 n) random pixels set to 0, the method not told which. Draws: rank
12000-12004, screen 12100-12129, report 12200-12229.

Retrieval: phase 1 momentum (beta 0.9, 4000 steps, at 1/4 of the code block's gd stability
limit) on the code with the cue pinned; phase 2 gd at 1/4 of the joint limit, run in
4000-step stretches until no pixel moves more than 1/20 of the 8-bit tolerance over two
stretches in a row (at most 80 000 steps), then a tenth of the steps run so far at 0.1x the
step. A cue is recalled when every pixel is within 2/255 of its source (exact at 8 bit).

    select    per context: the grid omega_rel in (0.002, 0.01, 0.05, 0.2, 0.8) x c in (0.2,
              0.35, 0.5) x centred or not, mu ratio 10, on the rank draws; the 2 best by mean
              exact recall (ties to the earlier cell) on the screen draws, the best there is the
              pick; the grid is extended past an edge as color.cells_for describes. Then the
              pick on the report draws and (report_x3) the first 5 report draws again with
              phase 2 at least three times as long (resumable, JSONL in --out)
    figures   fig_hopfield_gray_examples: draw 12200 of each context through its engine; the
              shown cue is the draw's first cue of the row's pattern, except the MNIST Gaussian
              row, whose cue is chosen by outcome: the draw's first cue that is recalled
              exactly and whose source is not 3 or 7 (it is cue 0, a 0). The erased pixels are
              the first of an argsort of uniforms, and single and double precision give
              different pixels from one seed: every record drew them in double precision, the
              paper's figure in single, so the figure's erasure cues are not the records' draw
              12200
    report    from the records (--records, default data/hopfield/color/): each context's pick,
              its report-band recall and the x3 check -> out/hopfield_color/report.md
    check     the picks replayed from the records; draw 12200 of each context re-run: every
              cue's outcome and the draw's phase-2 steps must equal the record's; and the
              figure's four rows must show the cue, source, final pixel error and phase-2
              steps of the paper's figure (data/hopfield/color/figure.json)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch                                           # noqa: E402

from support import harness as H                       # noqa: E402
from support.hopfield import color as C                # noqa: E402

DATA = ROOT / "data" / "hopfield" / "color"
OUT = ROOT / "out" / "hopfield_color"
FIGURE_MASKS = torch.float32
# (library, family, level, the row's pattern, row label); ("success", skip) = the draw's first
# exactly recalled cue whose source is not in `skip`
ROWS = (
    ("mnist14", "gaussian", 3.2, ("success", (3, 7)), ("Gaussian,", r"$\sigma = 3.2$")),
    ("mnist14", "erase", 0.7, 7, (r"$70\%$", "erased")),
    ("cifar16", "gaussian", 3.2, 7, ("Gaussian,", r"$\sigma = 3.2$")),
    ("cifar16", "erase", 0.7, 3, (r"$70\%$", "erased")),
)


def _job(j):
    """Worker: (library, family, level, cell, band) -> one record."""
    H.single_thread()
    name, fam, lev, cell, band = j
    return C.evaluate(C.library(name), fam, lev, tuple(cell), band)


def _key(j):
    name, fam, lev, cell, band = j
    return C.key(name, fam, lev, tuple(cell), band)


def select(args):
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "records.jsonl"
    have = H.load(path)
    for name, fam, lev in C.CONTEXTS:
        while True:                   # rank and screen until the grid stops growing
            pk, need = C.select(have, name, fam, lev)
            if not need:
                break
            have = H.run(need, f"{name} {fam} {need[0][-1]}", args.workers, path,
                         key=_key, fn=_job)
        have = H.run([(name, fam, lev, pk, b) for b in ("report", "report_x3")],
                     f"{name} {fam} report", args.workers, path, key=_key, fn=_job)
        print(f"  {name} {fam} {lev}: pick {pk}")


def _rec(recs, name, fam, lev, cell, band):
    return recs.get(C.key(name, fam, lev, tuple(cell), band))


def report(args):
    recs = H.records(args.records, "records")
    lines = ["# Grayscale and RGB central units (fig:hopfield-color)", "",
             "| library | corruption | pick (omega_rel, c, mu ratio, centred) | grid cells | "
             "report recall (30 draws) | x3 check: read-outs changed |", "|---|---|---|---|---|---|"]
    for name, fam, lev in C.CONTEXTS:
        pk, _ = C.select(recs, name, fam, lev)
        rep = _rec(recs, name, fam, lev, pk, "report")
        x3 = _rec(recs, name, fam, lev, pk, "report_x3")
        n = min(len(rep["exact_cues"]), len(x3["exact_cues"]))
        changed = sum(a != b for a, b in zip(rep["exact_cues"][:n], x3["exact_cues"][:n]))
        lines.append(f"| {name} | {fam} {lev} | {pk} | "
                     f"{len(C.cells_for(recs, name, fam, lev))} | "
                     f"{statistics.fmean(rep['exact8']):.3f} | {changed} of {n} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {args.out / 'report.md'}")


def run_rows(recs, mask_dtype):
    """Each row's draw 12200 through its engine, with the erasure masks drawn in `mask_dtype`.
    Returns the figure's rows and, per row, the draw's outcomes and phase-2 steps."""
    rows, runs = [], []
    for name, fam, lev, pat, label in ROWS:
        lib = C.library(name)
        pk, _ = C.select(recs, name, fam, lev)
        c, x, z, z1, steps, cw = C.draw0(lib, fam, lev, pk, mask_dtype=mask_dtype)
        exact = (x - lib.F[c.src]).abs().amax(-1) <= C.EXACT8
        if isinstance(pat, tuple):
            i = next(k for k in range(len(c.src)) if bool(exact[k]) and int(c.src[k]) not in pat[1])
        else:
            i = int((c.src == pat).nonzero()[0])
        src = int(c.src[i])
        read1 = z1[i:i + 1] @ cw.U + cw.b
        rows.append(dict(library=name, family=fam, label=label, lib=lib,
                         images=(lib.F[src], c.x[i], read1[0], x[i])))
        runs.append(dict(library=name, family=fam, level=lev, cell=pk, cue=i, source=src,
                         by_outcome=isinstance(pat, tuple), exact=exact.tolist(),
                         steps2=steps, error=float((x[i] - lib.F[src]).abs().max())))
    return rows, runs


def figures(args):
    from support.hopfield import color_figures as F
    rows, runs = run_rows(H.records(args.records, "records"), FIGURE_MASKS)
    F.examples(rows)
    for r in runs:
        print(f"  {r['library']} {r['family']} {r['level']}: cue {r['cue']} of draw 12200, "
              f"source {r['source']}{' (chosen by outcome)' if r['by_outcome'] else ''}, "
              f"max pixel error {r['error']:.2e}, phase 2 {r['steps2']} steps")
    print("-> figures/fig_hopfield_gray_examples.{pdf,png}")


def check(args):
    recs = H.records(args.records, "records")
    ok = True
    print("the records' draw 12200 (double-precision erasure masks):")
    _, runs = run_rows(recs, torch.float64)
    for r in runs:
        rep = _rec(recs, r["library"], r["family"], r["level"], r["cell"], "report")
        mism = sum(a != b for a, b in zip(r["exact"], rep["exact_cues"][:100]))
        good = (tuple(r["cell"]) == C.PICKS[(r["library"], r["family"])] and mism == 0
                and r["steps2"] == rep["steps2"][0])
        ok &= good
        print(f"  {r['library']} {r['family']} {r['level']}: pick {r['cell']}, "
              f"{100 - mism}/100 outcomes as recorded, phase-2 steps {r['steps2']} "
              f"(record {rep['steps2'][0]})  {'ok' if good else 'MISMATCH'}")
    print("the figure's rows (single-precision erasure masks):")
    fig = json.loads((pathlib.Path(args.records) / "figure.json").read_text())
    _, runs = run_rows(recs, FIGURE_MASKS)
    for r, f in zip(runs, fig):
        good = (r["cue"] == f["cue_index"] and r["source"] == f["pattern"]
                and r["exact"][r["cue"]] == f["exact"] and r["error"] == f["max_pixel_error"]
                and r["steps2"] == f["phase2_steps"])
        ok &= good
        print(f"  {r['library']} {r['family']} {r['level']}: cue {r['cue']}, source "
              f"{r['source']}, error {r['error']:.6g} (figure {f['max_pixel_error']:.6g}), "
              f"phase-2 steps {r['steps2']}  {'ok' if good else 'MISMATCH'}")
    print("check PASSED" if ok else "check FAILED")
    return ok


STAGES = {"select": select, "report": report, "figures": figures, "check": check}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+", choices=STAGES, metavar="stage")
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for stage in args.stages:
        ok &= STAGES[stage](args) is not False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
