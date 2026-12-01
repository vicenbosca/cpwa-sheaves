#!/usr/bin/env python
"""Appendix D.4 (tab:nn-beyond): joint diffusion on eighteen further networks and tasks.

    python scripts/nn_beyond.py <stage> [...] [--workers N] [--records DIR]

Selection and measurement (each writes into out/nn_beyond/, resumable):

    limits        the stability limit 2 / lambda_max of every network     (~1 min)
    control       the regression controls: rank band, anchor probes, screen  (~6 CPU-h)
    search        the joint (eta_A, eta) of every network, grown to interior (~60 CPU-h)
    adam-control  the classification controls, Adam only                   (~0.3 CPU-h)
    report        joint pick and control on the 12 held-out seeds           (~7 CPU-h)

CPU-hours are the recorded run times of the shipped records, summed; one torch thread per
run. Reading (no training):

    table     tab:nn-beyond from the records -> out/nn_beyond/table.{md,tex}
    replay    re-derive every selection from the records and compare with the picks
    fields    the decision-boundary data of fig:nn-boundaries (bottom row), [2,25,4] at
              seed 5200 -> out/nn_beyond/boundaries_multiclass.npz            (~10 s)
    check     re-run a small subset from scratch and compare with data/nn/beyond/

`table` and `replay` read data/nn/beyond/ (the shipped records) unless --records names
another folder, e.g. out/nn_beyond after a re-run. The selection stages read and write
out/nn_beyond/ only, so they reproduce from nothing; a stage needing an earlier one's
picks or limits takes them from out/nn_beyond/ when present, else from data/nn/beyond/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from support import harness as H  # noqa: E402
from support.nn import beyond as B  # noqa: E402

DATA = ROOT / "data" / "nn" / "beyond"
OUT = ROOT / "out" / "nn_beyond"
REGRESSION_ARCS = ("depth", "variants", "saddle")
COMPARED = ("status", "train", "test", "score", "baseline", "stop", "acc")


# ----------------------------------------------------------------------- picks i/o

def _load(name):
    for folder in (OUT, DATA):
        if (folder / name).exists():
            return B.load_json(folder / name)
    return {}


def _save(name, update):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    cur = B.load_json(path) if path.exists() else {}
    for k, v in update.items():
        cur.setdefault(k, {}).update(v) if isinstance(v, dict) else cur.__setitem__(k, v)
    path.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n")
    print(f"  -> {path}")


def _records(workers):
    return B.Records(write=OUT, workers=workers)


# --------------------------------------------------------------------- run stages

def stage_limits(args):
    out = {}
    for _, rows in B.ROWS:
        for arc, a, _ in rows:
            t0 = time.perf_counter()
            out[f"{arc}|{a}"] = B.stability_limit(arc, a)
            print(f"  {arc}|{a}: limit {out[f'{arc}|{a}']['limit']:.6g} "
                  f"({time.perf_counter() - t0:.1f}s)")
    _save("limits.json", out)


def stage_control(args):
    rec = _records(args.workers)
    _save("picks.json", {"control": {arc: B.control(rec, arc) for arc in REGRESSION_ARCS}})


def stage_search(args):
    rec, limits = _records(args.workers), _load("limits.json")
    _save("picks.json", {"tune": {arc: B.search(rec, arc, B.ARCS[arc]["archs"], limits)
                                  for arc in B.ARCS}})


def stage_adam_control(args):
    _save("picks.json", {"adam_control": B.adam_control(_records(args.workers))})


def stage_report(args):
    rec, picks = _records(args.workers), _load("picks.json")
    for arc, jobs in B.report_jobs(picks).items():
        rec.run(arc, jobs, f"{arc} report")


# ------------------------------------------------------------------- read stages

def _sig(v, n=3):
    s = f"{v:#.{n}g}"
    return s[:-1] if s.endswith(".") else s


def format_rows(rows):
    """(markdown lines, LaTeX lines) of tab:nn-beyond: eta_A, eta x 1e3, medians x 1e3 to
    three significant digits, ratio to three; bold = the winner when resolved, else both."""
    md = ["| network | eta_A | eta (1e-3) | joint (1e-3) | backprop (1e-3) | ratio | "
          "verdict | control |", "|---|---|---|---|---|---|---|---|"]
    tex, group = [], None
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            md.append(f"| *{group}* | | | | | | | |")
            tex.append(f"\\multicolumn{{6}}{{l}}{{{group}}} \\\\")
        j, b = _sig(r["joint"] * 1e3), _sig(r["backprop"] * 1e3)
        jb = [f"\\textbf{{{x}}}" if bold else f"${x}$" for x, bold in zip((j, b), r["bold"])]
        eta = f"{r['eta'] * 1e3:g}"
        md.append(f"| {r['label']} | {r['eta_A']:.2f} | {eta} | {'**' + j + '**' if r['bold'][0] else j} "
                  f"| {'**' + b + '**' if r['bold'][1] else b} | {_sig(r['ratio'])} | "
                  f"{r['verdict']} ({max(r['joint_better'], r['n'] - r['joint_better'])}/{r['n']}, "
                  f"p={r['p']:.3g}, CI [{r['ci'][0]:+.3g}, {r['ci'][1]:+.3g}]) | "
                  f"{r['control'][0]} {r['control'][1]:g} |")
        net, *rest = r["label"].split(", ")
        label = f"${net}$" + "".join(f", ${x}$" for x in rest)
        tex.append(f"{label} & ${r['eta_A']:.2f}$ & ${eta}$ & {jb[0]} & {jb[1]} & "
                   f"${_sig(r['ratio'])}$ \\\\")
    return md, tex


def stage_table(args):
    rec = B.Records(read=[args.records], quiet=True)
    picks = B.load_json(args.records / "picks.json")
    rows = B.table_rows(rec, picks)
    md, tex = format_rows(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    (OUT / "table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))
    print(f"  -> {OUT / 'table.md'}, {OUT / 'table.tex'}")
    return rows


def replay(folder, quiet=True):
    """Every selection re-derived from the records in `folder`, without running anything.
    Returns (derived picks, stored picks)."""
    rec = B.Records(read=[folder], quiet=quiet)
    stored = B.load_json(folder / "picks.json")
    limits = B.load_json(folder / "limits.json")
    derived = {"control": {arc: B.control(rec, arc) for arc in REGRESSION_ARCS},
               "tune": {arc: B.search(rec, arc, B.ARCS[arc]["archs"], limits)
                        for arc in B.ARCS},
               "adam_control": B.adam_control(rec)}
    return derived, stored


def compare_picks(derived, stored):
    """[(path, derived, stored)] for every stored pick the replay does not reproduce."""
    bad = []
    for arc, rows in stored["control"].items():
        for a, want in rows.items():
            got = derived["control"][arc].get(a)
            if a == "_anchor":
                if got != want:
                    bad.append((f"control/{arc}/_anchor", got, want))
                continue
            for f in ("ladder", "chosen", "source"):
                if got is None or got.get(f) != want.get(f):
                    bad.append((f"control/{arc}/{a}/{f}", got and got.get(f), want.get(f)))
    for arc, rows in stored["tune"].items():
        for a, want in rows.items():
            got = derived["tune"][arc].get(a)
            if got != want:
                bad.append((f"tune/{arc}/{a}", got, want))
    for a, want in stored["adam_control"].items():
        got = derived["adam_control"].get(a)
        if got is None or any(got[f] != want[f] for f in ("chosen", "candidates", "grid",
                                                         "interior", "rounds")):
            bad.append((f"adam_control/{a}", got, want))
    return bad


def stage_replay(args):
    derived, stored = replay(args.records, quiet=False)
    bad = compare_picks(derived, stored)
    print(f"\nreplay from {args.records}: "
          + ("every stored pick reproduced" if not bad else f"{len(bad)} MISMATCHES"))
    for b in bad:
        print("  ", b)
    return not bad


FIELD_ROW = ("blobs", "C4_1H", 5200)


def boundary_fields(records_folder, n=200, lim=3.2):
    """The [2,25,4] networks at seed 5200, each at its validation-minimum stop: test
    points, labels, predictions and class probabilities on an n x n grid of [-lim, lim]^2.
    Checks each retrained network's test cross-entropy and accuracy against its record."""
    import torch
    from sheaf.network import forward
    arc, arch, seed = FIELD_ROW
    picks = B.load_json(records_folder / "picks.json")
    method, control = B.joint_cell(picks, arc, arch), B.control_cell(picks, arc, arch)
    have = B.Records(read=[records_folder], quiet=True).have(arc)
    dims = B.dims_for(arch)
    tt, val, labels = B.data(arc, arch)
    g = np.linspace(-lim, lim, n)
    gx, gy = np.meshgrid(g, g)
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], -1), dtype=torch.float64)
    fields = {"gx": gx, "gy": gy, "Xte": tt[2].numpy(), "lab": labels.numpy()}
    ok = True
    for tag, j, cell in (("adam", B.job(arc, arch, method[0], method[1], seed), method),
                         ("backprop", B.bp_job(arc, arch, control[0], control[1], seed),
                          control)):
        r = have.get(B.key(j)) or B.run_one(j)
        make, _ = B.make_run(j)
        sh, h = make(max(r["stop"], 1))
        with torch.no_grad():
            pred = forward(sh, tt[2]).argmax(-1)
            acc = (pred == labels).double().mean().item()
            same = (float(f"{h['test'][-1]:.6g}"), float(f"{acc:.6g}")) == (r["score"], r["acc"])
            ok &= same
            print(f"  {tag} at stop {r['stop']}: test CE and accuracy "
                  f"{'match the record' if same else 'DIFFER from the record'}")
            fields[f"{tag}_p"] = torch.softmax(forward(sh, grid), -1).numpy().reshape(
                *gx.shape, dims[-1])
            fields[f"{tag}_pred"] = pred.numpy()
            fields[f"{tag}_stop"] = r["stop"]
            fields[f"{tag}_cell"] = np.array([str(x) for x in cell])
    return fields, ok


def stage_fields(args):
    fields, ok = boundary_fields(args.records)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "boundaries_multiclass.npz", **fields)
    print(f"  -> {OUT / 'boundaries_multiclass.npz'}")
    return ok


# --------------------------------------------------------------------------- check

CHECK_ROWS = (("depth", "W10"), ("saddle", "2H"), ("blobs", "C4_1H"))
CHECK_LIMITS = ("depth|W10", "blobs|C4_1H")


def stage_check(args):
    """Re-run from scratch: two stability limits, joint and control of three rows at
    held-out seed 5200, and the boundary fields; replay every selection. Exit 1 on any
    difference from data/nn/beyond/."""
    import shutil
    t0, fails = time.perf_counter(), []
    shutil.rmtree(OUT / "check", ignore_errors=True)        # every check run is fresh
    limits = B.load_json(DATA / "limits.json")
    for name in CHECK_LIMITS:
        arc, a = name.split("|")
        got = B.stability_limit(arc, a)
        ok = got == limits[name]
        print(f"  limit {name}: {got['limit']:.10g} {'== stored' if ok else '!= stored ' + str(limits[name])}")
        fails += [] if ok else [f"limit {name}"]
    picks = B.load_json(DATA / "picks.json")
    stored = B.Records(read=[DATA], quiet=True)
    fresh = B.Records(write=OUT / "check", workers=args.workers)
    for arc, a in CHECK_ROWS:
        m, c = B.joint_cell(picks, arc, a), B.control_cell(picks, arc, a)
        jobs = [B.job(arc, a, m[0], m[1], 5200), B.bp_job(arc, a, c[0], c[1], 5200)]
        new = fresh.run(arc, jobs, f"check {arc} {a}")
        for j in jobs:
            want, got = stored.have(arc)[B.key(j)], new[B.key(j)]
            diff = [f for f in COMPARED if want.get(f) != got.get(f)]
            print(f"  {B.key(j)}: {'identical' if not diff else 'DIFFERS in ' + str(diff)}"
                  f"  ({got.get('seconds', 0):.0f}s)")
            fails += [B.key(j)] if diff else []
    fields, ok = boundary_fields(DATA)
    ref = np.load(DATA / "boundaries_multiclass.npz")
    same = sorted(ref.files) == sorted(fields) and all(
        np.array_equal(ref[k], fields[k]) for k in ref.files)
    print(f"  boundary fields: {'identical to the stored npz' if same and ok else 'DIFFER'}")
    fails += [] if same and ok else ["boundary fields"]
    derived, want = replay(DATA)
    bad = compare_picks(derived, want)
    print(f"  replay of every selection: {'reproduced' if not bad else str(len(bad)) + ' mismatches'}")
    fails += [str(b[0]) for b in bad]
    print(f"\ncheck {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)} "
          f"in {time.perf_counter() - t0:.0f}s")
    return not fails


STAGES = {"limits": stage_limits, "control": stage_control, "search": stage_search,
          "adam-control": stage_adam_control, "report": stage_report,
          "table": stage_table, "replay": stage_replay, "fields": stage_fields,
          "check": stage_check}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+", choices=STAGES)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--records", type=pathlib.Path, default=DATA,
                    help="the records `table`, `replay` and `fields` read (default: shipped)")
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for s in args.stages:
        res = STAGES[s](args)
        ok &= res is not False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
