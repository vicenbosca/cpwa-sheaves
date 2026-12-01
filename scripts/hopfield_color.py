#!/usr/bin/env python
"""Appendix E.5, grayscale and RGB central units: the per-corruption selection of the anchor
constants and fig_hopfield_gray_examples (MNIST and CIFAR-10, P = 10, Gaussian noise
sigma 3.2 and 70% erasure).

    python scripts/hopfield_color.py <stage> [<stage> ...] [--records DIR] [--out DIR]
                                     [--workers N]

The images are downloaded once into data/raw/ (MNIST t10k, the CIFAR-10 test batch) and
checked against their published MD5s.

    select    per context: every grid cell on the 5 rank draws, the 2 best on the 30 screen
              draws, the pick on the 30 report draws and (report_x3) the first 5 report draws
              again with phase 2 at least three times as long; the grid is extended past an
              edge as support/hopfield/color.py describes (resumable, JSONL in --out)
    figures   fig_hopfield_gray_examples: draw 12200 of each context through its engine; the
              shown cue is the draw's first cue of the row's pattern, except the MNIST Gaussian
              row, whose cue is chosen BY OUTCOME: the draw's first cue that is recalled
              exactly and whose source is not 3 or 7 (it is cue 0, a 0)
    report    from the records (--records, default data/hopfield/color/): each context's pick,
              its report-band recall and the x3 check -> out/hopfield_color/report.md
    check     the picks replayed from the shipped records; draw 12200 of each context re-run:
              every cue's outcome and the draw's phase-2 steps must equal the record's; and
              the figure's four rows must show the cue, source, final pixel error and phase-2
              steps of the paper's figure (data/hopfield/color/figure.json)

Erasure masks: the erased pixels are chosen by sorting uniforms, and single and double
precision give different pixels from one seed. Every record drew them in double precision
(and the records' draw 12200 reproduces cue for cue that way); the paper's figure drew its two
erasure rows in single precision, so `figures` does too and its erasure cues are not the
records' draw 12200.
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
FIGURE_MASKS = torch.float32       # the precision the paper's figure drew its erasure masks in
OUT = ROOT / "out" / "hopfield_color"
# (library, family, level, stage, the row's pattern, row label); ("success", skip) = the
# draw's first exactly recalled cue whose source is not in `skip`
ROWS = (
    ("mnist14", "gaussian", 3.2, "s6f", ("success", (3, 7)), ("Gaussian,", r"$\sigma = 3.2$")),
    ("mnist14", "erase", 0.7, "s6f", 7, (r"$70\%$", "erased")),
    ("cifar16", "gaussian", 3.2, "s7b", 7, ("Gaussian,", r"$\sigma = 3.2$")),
    ("cifar16", "erase", 0.7, "s7b", 3, (r"$70\%$", "erased")),
)


def load(rdir):
    rdir = pathlib.Path(rdir)
    plain = rdir / "records.jsonl"
    return H.load(plain if plain.exists() else rdir / "records.jsonl.gz")


def _job(j):
    """Worker: (library, stage, family, level, cell, band) -> one record."""
    H.single_thread()
    name, stage, fam, lev, cell, band = j
    return C.evaluate(C.library(name), stage, fam, lev, tuple(cell), band)


def _key(j):
    name, stage, fam, lev, cell, band = j
    return C.key(stage=stage, lib=name, family=fam, level=lev, method="CW", cell=tuple(cell),
                 band=band)


def select(args):
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "records.jsonl"
    run = lambda jobs, label: H.run(jobs, label, args.workers, path, key=_key, fn=_job)
    for name, fam, lev, stage in C.CONTEXTS:
        have = H.load(path)
        while True:                       # the grid grows while its pick sits on an edge
            cells = C.cells_for(have, stage, name, fam, lev)
            have = run([(name, stage, fam, lev, c, "rank") for c in cells], f"{name} {fam} rank")
            if C.cells_for(have, stage, name, fam, lev) == cells:
                break
        means = {c: statistics.fmean(_rec(have, name, stage, fam, lev, c, "rank")["exact8"])
                 for c in cells}
        short = C.pick(means, top=C.SHORTLIST, order=cells.index)
        have = run([(name, stage, fam, lev, c, "screen") for c in short], f"{name} {fam} screen")
        pk = C.select(have, stage, name, fam, lev)
        run([(name, stage, fam, lev, pk, b) for b in ("report", "report_x3")],
            f"{name} {fam} report")
        print(f"  {name} {fam} {lev}: pick {pk}")


def _rec(recs, name, stage, fam, lev, cell, band):
    return recs.get(C.key(stage=stage, lib=name, family=fam, level=lev, method="CW",
                          cell=tuple(cell), band=band))


def report(args):
    recs = load(args.records)
    lines = ["# Grayscale and RGB central units (fig:hopfield-color)", "",
             "| library | corruption | pick (omega_rel, c, mu ratio, centred) | grid cells | "
             "report recall (30 draws) | x3 check: read-outs changed |", "|---|---|---|---|---|---|"]
    for name, fam, lev, stage in C.CONTEXTS:
        pk = C.select(recs, stage, name, fam, lev)
        rep = _rec(recs, name, stage, fam, lev, pk, "report")
        x3 = _rec(recs, name, stage, fam, lev, pk, "report_x3")
        n = min(len(rep["exact_cues"]), len(x3["exact_cues"]))
        changed = sum(a != b for a, b in zip(rep["exact_cues"][:n], x3["exact_cues"][:n]))
        lines.append(f"| {name} | {fam} {lev} | {pk} | "
                     f"{len(C.cells_for(recs, stage, name, fam, lev))} | "
                     f"{statistics.fmean(rep['exact8']):.3f} | {changed} of {n} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {args.out / 'report.md'}")


def run_rows(recs, mask_dtype):
    """Each row's draw 12200 through its engine, with the erasure masks drawn in `mask_dtype`.
    Returns the figure's rows and, per row, the draw's outcomes and phase-2 steps."""
    rows, runs = [], []
    for name, fam, lev, stage, pat, label in ROWS:
        lib = C.library(name)
        pk = C.select(recs, stage, name, fam, lev)
        c, x, z, z1, steps, cw = C.draw0(lib, stage, fam, lev, pk, mask_dtype=mask_dtype)
        exact = (x - lib.F[c.src]).abs().amax(-1) <= C.EXACT8
        if isinstance(pat, tuple):
            i = next(k for k in range(len(c.src)) if bool(exact[k]) and int(c.src[k]) not in pat[1])
        else:
            i = int((c.src == pat).nonzero()[0])
        src = int(c.src[i])
        read1 = z1[i:i + 1] @ cw.U + cw.b
        rows.append(dict(library=name, family=fam, label=label, lib=lib,
                         images=(lib.F[src], c.x[i], read1[0], x[i])))
        runs.append(dict(library=name, family=fam, level=lev, stage=stage, cell=pk, cue=i,
                         source=src, by_outcome=isinstance(pat, tuple), exact=exact.tolist(),
                         steps2=steps, error=float((x[i] - lib.F[src]).abs().max())))
    return rows, runs


def figures(args):
    from support.hopfield import color_figures as F
    rows, runs = run_rows(load(args.records), FIGURE_MASKS)
    F.examples(rows)
    for r in runs:
        print(f"  {r['library']} {r['family']} {r['level']}: cue {r['cue']} of draw 12200, "
              f"source {r['source']}{' (chosen by outcome)' if r['by_outcome'] else ''}, "
              f"max pixel error {r['error']:.2e}, phase 2 {r['steps2']} steps")
    print("-> figures/fig_hopfield_gray_examples.{pdf,png}")


def check(args):
    recs = load(args.records)
    want = {("mnist14", "gaussian"): (0.8, 0.35, 10.0, False),
            ("mnist14", "erase"): (0.0005, 0.2, 10.0, False),
            ("cifar16", "gaussian"): (0.05, 0.5, 10.0, False),
            ("cifar16", "erase"): (0.0005, 0.2, 10.0, False)}
    ok = True
    print("the records' draw 12200 (double-precision erasure masks):")
    _, runs = run_rows(recs, torch.float64)
    for r in runs:
        rep = _rec(recs, r["library"], r["stage"], r["family"], r["level"], r["cell"], "report")
        mism = sum(a != b for a, b in zip(r["exact"], rep["exact_cues"][:100]))
        good = (tuple(r["cell"]) == want[(r["library"], r["family"])] and mism == 0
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
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for stage in args.stages:
        if stage == "check":
            ok &= check(args)
        else:
            {"select": select, "report": report, "figures": figures}[stage](args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
