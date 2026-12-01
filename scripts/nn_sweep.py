#!/usr/bin/env python
"""Appendix D.1-D.3: the step-size selection, tab:nn-hyper, tab:nn-results, the counts the text
quotes, and the figures fig:nn-regression, fig:nn-bands and fig:nn-boundaries.

    python scripts/nn_sweep.py <stage> [<stage> ...] [--arc regression|classification|both]
                               [--workers N] [--records DIR] [--out DIR] [--seeds N]

Selection (runs training; resumable, one JSONL per task in --out, default out/nn_sweep/):
    gate     the seed-42 runs of every selected cell, checked against the recorded values
    rank     the whole grid on the first rank seed, then the best LADDER cells on all five
    screen   thirty fresh seeds: reject any cell with a diverged or collapsed run (and, for
             classification, a median training roughness above 1.5 decades), rank the
             survivors, and require the pick to be healthy on seeds 42-44
    report   the thirty held-out seeds, at the selected cells
    (support/nn/protocol.py declares the grids, bands and rules; support/nn/stages.py runs them.)

From records (no training; --records DIR, default data/nn/sweep/, the shipped records):
    summary  the protocol's own summary tables (operating points, paired comparisons)
    tables   tab:nn-hyper and tab:nn-results (bold = best median and every arm the sign test
             does not resolve against it), every pairwise count -> out/nn_sweep/tables.{md,tex}
    figures  fig_nn_regression_1H (seed 42), fig_nn_bands_regression (held-out band) and
             fig_nn_boundaries (binary row from boundaries_binary.npz, multiclass row from
             --multiclass, default data/nn/beyond/boundaries_multiclass.npz) -> figures/
    replay   re-derive every pick: the selection stages run over a copy of the records, so
             they find every job already recorded and train nothing; the picks must equal
             the recorded ones

Verification (training, minutes):
    fields   retrain the binary boundary networks (seed 42, each stopped at its recorded
             validation minimum) -> --out/boundaries_binary.npz
    check    re-run the seed-42 run of every selected cell (both tasks, both depths) and the
             first classification report seed, plus `fields`; every recorded field must equal
             the shipped record, and the fields must equal the shipped ones
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from support import harness as H                      # noqa: E402
from support.nn import arcs as A                      # noqa: E402
from support.nn import protocol as P                  # noqa: E402
from support.nn import stages as S                    # noqa: E402
from support.nn import tables as T                    # noqa: E402

DATA = ROOT / "data" / "nn" / "sweep"
OUT = ROOT / "out" / "nn_sweep"
MULTICLASS = ROOT / "data" / "nn" / "beyond" / "boundaries_multiclass.npz"
SELECTION = ("gate", "rank", "screen", "report")


def records_path(rdir, arc):
    """<arc>.jsonl in a run directory, <arc>.jsonl.gz in the shipped one."""
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{arc}.jsonl"
    return plain if plain.exists() else rdir / f"{arc}.jsonl.gz"


def load_records(rdir, arcs=P.ARCS):
    have = {}
    for arc in arcs:
        have |= H.load(records_path(rdir, arc))
    return have


# ------------------------------------------------------------------------------ stages

def selection(stage, arcs, args):
    args.out.mkdir(parents=True, exist_ok=True)
    for arc in arcs:
        S.STAGES[stage](arc, workers=args.workers, path=args.out / f"{arc}.jsonl",
                        out=args.out, limit=args.seeds)


def summary(arcs, args):
    from support.nn import report as R
    work = args.out / "summary"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pathlib.Path(args.records) / "picks.json", work / "picks.json")
    for arc in arcs:
        R.summary(arc, out=work, path=records_path(args.records, arc))


def tables(args):
    have = load_records(args.records)
    res = T.results(have)
    md = ["# tab:nn-hyper (eta_A per training point; eta on the maps, Momentum in the "
          "moving-average form)", ""]
    for col, row in T.hyper().items():
        md.append(f"- {col[0]} {col[1]}: " + ", ".join(
            f"{a} {v if isinstance(v, float) else f'{v[0]:g} / {v[1]:g}'}" for a, v in row.items()))
    md += ["", "# tab:nn-results (held-out medians [q25, q75]; bold = best and unresolved "
           "against it)", ""] + T.markdown(res)
    tex = ["% tab:nn-hyper"] + T.latex_hyper() + ["", "% tab:nn-results"] + T.latex_results(res)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    (args.out / "tables.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))
    print("\n".join(tex))
    print(f"\n-> {args.out / 'tables.md'}, {args.out / 'tables.tex'}")
    return res


def curves(have, arch, arm, seeds):
    """(steps, train curves, test curves) of the selected regression cell at `seeds`."""
    cell = T.cellspec(P.SHIPPED["regression"][arch][arm])
    recs = [have[A.key(A.arm_job("regression", arch, arm, cell, s))] for s in seeds]
    return recs[0]["step"], [r["train_curve"] for r in recs], [r["test_curve"] for r in recs]


def figures(args):
    import numpy as np
    from support.nn import figures as F
    have = load_records(args.records, ("regression",))
    band = P.ARCS["regression"]["bands"]["report"]
    d = {}
    for arch in P.ARCHS:
        for arm in P.ARMS:
            step, tr, te = curves(have, arch, arm, band)
            d[f"{arch}_step"] = np.array(step)
            d[f"{arch}_{arm}_train"], d[f"{arch}_{arm}_test"] = np.array(tr), np.array(te)
    F.bands(d)
    one = {}
    for arm in P.ARMS:
        step, tr, te = curves(have, "1H", arm, [P.FIGURE_SEED])
        one[arm] = {"train": tr[0], "test": te[0]}
    F.regression(np.array(step), one)
    fields = pathlib.Path(args.records) / "boundaries_binary.npz"
    if not fields.exists():
        fields = DATA / "boundaries_binary.npz"
    multi = pathlib.Path(args.multiclass)
    if not multi.exists():
        print(f"!! {multi} not found: fig_nn_boundaries needs the multiclass fields "
              f"(scripts/nn_beyond.py fields)")
        return
    F.boundaries(np.load(fields), np.load(multi))
    print("-> figures/fig_nn_regression_1H, fig_nn_bands_regression, fig_nn_boundaries")


def replay(arcs, args):
    """The selection stages over a copy of the records: nothing to train, same picks."""
    work = args.out / "replay"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shipped = json.loads((pathlib.Path(args.records) / "picks.json").read_text())
    ok = True
    for arc in arcs:
        src, dest = records_path(args.records, arc), work / f"{arc}.jsonl"
        opener = gzip.open if src.suffix == ".gz" else open
        with opener(src, "rt") as fh:
            dest.write_text(fh.read())
        before = len(H.load(dest))
        for stage in SELECTION:
            S.STAGES[stage](arc, workers=1, path=dest, out=work)
        trained = len(H.load(dest)) - before
        got = json.loads((work / "picks.json").read_text())[arc]
        for stage in ("screen", "report"):
            same = _same(got[stage], shipped[arc][stage])
            ok &= same
            print(f"  {arc} {stage}: {'IDENTICAL to the recorded picks' if same else 'DIFFERS'}")
        same, notes = _same_ladders(arc, got["rank"], shipped[arc]["rank"], dest)
        ok &= same
        print(f"  {arc} rank: {'IDENTICAL to the recorded picks' if same and not notes else 'agrees' if same else 'DIFFERS'}")
        for n in notes:
            print(f"    {n}")
        print(f"  {arc}: {trained} runs had to be trained (0 expected)")
        ok &= trained == 0
    print("REPLAY PASSED" if ok else "REPLAY FAILED")
    return ok


def _same_ladders(arc, got, stored, path):
    """Rank ladders agree when each replayed ladder is a prefix of the recorded one and every
    recorded cell beyond it holds a collapsed run on the rank band. The recorded regression
    ladders were written before the collapse rule applied to that task; the rule only drops
    such cells from the tail, and no screen or report pick depends on them."""
    have = H.load(path)
    band = P.ARCS[arc]["bands"]["rank"]
    ok, notes = True, []
    for name, g in got.items():
        s = stored[name]
        n = len(g["ladder"])
        if g["ladder"] != s["ladder"][:n] or not _same(g["rank_score"], s["rank_score"]):
            ok = False
            notes.append(f"{name}: replayed {g['ladder']} vs recorded {s['ladder']}")
            continue
        arch, arm = name.split("|")
        for c in s["ladder"][n:]:
            js = [A.arm_job(arc, arch, arm, tuple(c), seed) for seed in band]
            _, bad = H.cell(have, js, key=A.key, field="score", reject=A.collapsed)
            collapsed = bad.get("collapsed", 0)
            ok &= collapsed > 0
            notes.append(f"{name}: recorded ladder also lists {c}, which holds {collapsed} "
                         f"collapsed run(s) on the rank band, so the collapse rule drops it")
    return ok, notes


def _same(a, b, rel=1e-12):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or abs(a - b) <= rel * max(abs(a), abs(b))
    return a == b


def fields(args, dest):
    """Retrain the binary task's two networks to their recorded stops; boundary fields."""
    import numpy as np
    import torch
    from sheaf.network import backprop_curve, bce, forward, train_curve
    H.single_thread()
    have = load_records(args.records, ("classification",))
    tt, val = A.data("classification")
    dims, dt = P.ARCS["classification"]["archs"]["1H"]
    g = np.linspace(-3.2, 3.2, 200)
    gx, gy = np.meshgrid(g, g)
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], -1), dtype=torch.float64)
    out = {"gx": gx, "gy": gy, "Xte": tt[2].numpy(), "Yte": tt[3].numpy().ravel()}
    for arm in ("adam", "backprop"):
        c = T.cellspec(P.SHIPPED["classification"]["1H"][arm])
        r = have[A.key(A.arm_job("classification", "1H", arm, c, P.FIGURE_SEED))]
        n = max(r["stop"], 1)
        if arm == "backprop":
            sh, h = backprop_curve(dims, n, tt, lr=c[0], seed=P.FIGURE_SEED, every=25,
                                   loss=bce, val=val)
        else:
            stalk, mlr = P.absolute_rates(dt, *c)
            sh, h = train_curve(dims, n, tt, hidden_optimizer="gd", hidden_lr=stalk * 300,
                                map_optimizer="adam", map_lr=mlr,
                                map_hparams=P.MAP_HPARAMS["adam"],
                                cost=A._cost("classification", dims), loss=bce,
                                seed=P.FIGURE_SEED, every=25, val=val)
        with torch.no_grad():
            zt = forward(sh, tt[2])
            acc = ((zt > 0).double() == tt[3]).double().mean().item()
            out[f"{arm}_p"] = torch.sigmoid(forward(sh, grid)).numpy().reshape(gx.shape)
            out[f"{arm}_pred"] = (zt > 0).double().numpy().ravel()
            out[f"{arm}_stop"] = r["stop"]
        assert A._r6(h["test"][-1]) == r["score"] and A._r6(acc) == r["acc"], \
            f"{arm}: retrained network differs from its record"
        print(f"  {arm}: stop {r['stop']}, test CE {A._r6(h['test'][-1])}, accuracy "
              f"{A._r6(acc)} -- equal to the record")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out)
    print(f"  -> {dest}")
    return dest


def check(args):
    """Re-run a subset and compare every recorded field with the shipped records."""
    import numpy as np
    work = args.out / "check"
    work.mkdir(parents=True, exist_ok=True)
    shipped = load_records(args.records)
    jobs = [A.arm_job(arc, arch, arm, T.cellspec(P.SHIPPED[arc][arch][arm]), s)
            for arc in P.ARCS for arch in P.ARCHS for arm in P.ARMS
            for s in ((P.FIGURE_SEED,) if arc == "regression"
                      else (P.FIGURE_SEED, P.ARCS[arc]["bands"]["report"][0]))]
    path = work / "check.jsonl"
    have = H.run(jobs, "check", args.workers, path, key=A.key, fn=A.run_one)
    bad = 0
    for j in jobs:
        new, old = have[A.key(j)], shipped[A.key(j)]
        diff = [k for k in old if k != "seconds" and new.get(k) != old[k]]
        bad += bool(diff)
        print(f"  {A.key(j):52s} {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
    dest = fields(args, work / "boundaries_binary.npz")
    a, b = np.load(dest), np.load(pathlib.Path(args.records) / "boundaries_binary.npz")
    same = a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
    print(f"  boundary fields: {'identical' if same else 'DIFFER'}")
    ok = bad == 0 and same
    print(f"CHECK {'PASSED' if ok else 'FAILED'}: {len(jobs) - bad} of {len(jobs)} runs "
          f"reproduce their records")
    return ok


# --------------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--arc", choices=(*P.ARCS, "both"), default="both")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--multiclass", type=pathlib.Path, default=MULTICLASS)
    ap.add_argument("--seeds", type=int, default=None,
                    help="truncate every band to N seeds -- a smoke test, not a result")
    args = ap.parse_args(argv)
    arcs = tuple(P.ARCS) if args.arc == "both" else (args.arc,)
    H.single_thread()
    ok = True
    for stage in args.stages:
        if stage in SELECTION:
            selection(stage, arcs, args)
        elif stage == "summary":
            summary(arcs, args)
        elif stage == "tables":
            tables(args)
        elif stage == "figures":
            figures(args)
        elif stage == "replay":
            ok &= replay(arcs, args)
        elif stage == "fields":
            fields(args, args.out / "boundaries_binary.npz")
        elif stage == "check":
            ok &= check(args)
        else:
            sys.exit(f"unknown stage {stage!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
