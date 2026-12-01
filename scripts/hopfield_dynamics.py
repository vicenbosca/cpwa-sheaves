#!/usr/bin/env python
"""Appendix E.3 and tab:hopfield-dynamics: the four dynamics in each phase of retrieval on the
central-unit sheaf of the ten digits.

    python scripts/hopfield_dynamics.py <stage> [<stage> ...] [--workers N] [--records DIR]
                                        [--out DIR] [--draws N]

Runs (resumable; JSONL in --out, default out/hopfield_dynamics/):
    steps   the step of each dynamics, used in both phases (tab:hopfield-steps). Each runs
            both phases through the library on the selection cues (100 per level at 4, 7 and
            10 flipped pixels, cue seed 1) at every step of its ladder -- heat flow and
            Momentum 0.005-0.08, RMSProp and Adam 0.001-0.1, doubling -- and the step with
            the best recall is kept, ties to the smaller step, a non-finite run scoring -1.
            A ladder whose best step is at its end is extended by a factor 2 past it, at
            most 4 rounds in all.
    grid    every (phase-1, phase-2) pair of dynamics, each at its selected step, on the 30
            held-out draws (100 cues per level, 1-10 flipped pixels). Phase 1 runs once per
            job and phase 2 once per cell. Any cell with RMSProp in either phase runs
            through the library, every other on the batched engine (support/hopfield/flows.py).
            The selected steps are read from the steps records in --records.

From records (no training; --records DIR, default data/hopfield/dynamics/):
    report  tab:hopfield-steps (the paper's form, flows.paper_form), tab:hopfield-phase-grid
            (mean recall over draws at 7 and 10 flipped pixels), tab:hopfield-dynamics (its
            diagonal: levels 1-3 pooled, 4, 7, 10, mean over 1-10) and the sign tests the text
            quotes -> --out/report.md, --out/report.tex. A comparison is an exact two-sided
            sign test on the 30 paired draws, ties dropped; resolved when p < 0.05.

Verification:
    check   re-run one rung of the step selection (Adam at its step), and on the first
            held-out draw the four diagonal cells plus Adam/RMSProp (library) and heat
            flow/Adam (engine); every recorded field must equal the shipped record.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from support import harness as H                         # noqa: E402
from support.hopfield import flows as F                  # noqa: E402
from support.hopfield import protocol                    # noqa: E402

DATA = ROOT / "data" / "hopfield" / "dynamics"
OUT = ROOT / "out" / "hopfield_dynamics"
LADDER = dict(gd=(0.005, 0.01, 0.02, 0.04, 0.08), momentum=(0.005, 0.01, 0.02, 0.04, 0.08),
              rmsprop=(0.001, 0.003, 0.01, 0.03, 0.1), adam=(0.001, 0.003, 0.01, 0.03, 0.1))
ROUNDS = 4
COLUMNS = (("1-3", (1, 2, 3)), ("4", (4,)), ("7", (7,)), ("10", (10,)),
           ("1-10", tuple(protocol.LEVELS)))


def records(rdir, name):
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def run_multi(jobs, fn, keys, path, workers, label):
    """Run every job one of whose records is missing; each job returns a list of records."""
    have = H.load(path)
    todo = [j for j in jobs if any(k not in have for k in keys(j))]
    print(f"=== {label}: {len(todo)} of {len(jobs)} jobs to run, {workers} worker(s)",
          flush=True)
    if not todo:
        return have
    path.parent.mkdir(parents=True, exist_ok=True)
    H.close_last_line(path)
    t0 = time.perf_counter()
    with path.open("a") as fh:
        for n, recs in enumerate(H.imap(fn, todo, workers), 1):
            for r in recs if isinstance(recs, list) else [recs]:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
                have[r["key"]] = r
            fh.flush()
            print(f"    {n}/{len(todo)}  {(time.perf_counter() - t0) / n:.0f} s/job", flush=True)
    return have


# ------------------------------------------------------------------------ selection

def picks(have):
    """{scheme: (lr, at_edge, rungs)} -- best selection recall, ties to the smaller step,
    a non-finite run scoring -1."""
    out = {}
    for s in F.OPTS:
        recs = sorted((r for r in have.values() if r["scheme"] == s), key=lambda r: r["lr"])
        if not recs:
            continue
        best = max(recs, key=lambda r: (r["select"] if r["finite"] else -1, -r["lr"]))
        lrs = [r["lr"] for r in recs]
        edge = best["lr"] in (lrs[0], lrs[-1]) and best["finite"]
        out[s] = (best["lr"], edge, [(r["lr"], r["select"]) for r in recs])
    return out


def next_rungs(have):
    """One step past every ladder whose best step is at its end (doubling or halving)."""
    return [(s, round(lr * 2 if lr == rungs[-1][0] else lr / 2, 8), F.STEPS)
            for s, (lr, edge, rungs) in picks(have).items() if edge]


def steps(args):
    path = args.out / "steps.jsonl"
    jobs = [(s, lr, F.STEPS) for s in F.OPTS for lr in LADDER[s]]
    for rnd in range(ROUNDS):
        have = run_multi(jobs, F.run_select, lambda j: [F.steps_key(*j)], path, args.workers,
                         f"steps, round {rnd}")
        more = [j for j in next_rungs(have) if F.steps_key(*j) not in have]
        if not more or rnd == ROUNDS - 1:
            break
        jobs += more
    for s, (lr, edge, _) in picks(H.load(path)).items():
        print(f"  {F.NAME[s]}: lr {lr:g}{'  (AT THE EDGE of its ladder)' if edge else ''}")


def replay_steps(have):
    """The selection replayed on recorded rungs, running nothing: (keys of the rungs it
    uses, picks). Raises KeyError if it needs a rung that was not recorded."""
    used = {F.steps_key(s, lr, F.STEPS) for s in F.OPTS for lr in LADDER[s]}
    for _ in range(ROUNDS - 1):
        more = {F.steps_key(*j) for j in next_rungs({k: have[k] for k in used})} - used
        if not more:
            break
        used |= more
    return used, picks({k: have[k] for k in used})


def selected(rdir):
    """The selected step of each dynamics, from the steps records in rdir."""
    pk = picks(records(rdir, "steps"))
    missing = [s for s in F.OPTS if s not in pk]
    if missing:
        sys.exit(f"no step selection for {missing} in {rdir} -- run `steps` first")
    return {s: pk[s][0] for s in F.OPTS}


def grid_jobs(lr, draws):
    """Per draw and phase-1 dynamics a: one job for the engine cells, one for the library
    cells (rmsprop in phase 2, or rmsprop in phase 1, which takes every phase 2)."""
    jobs = []
    for d in draws:
        for a in F.OPTS:
            groups = ([[(b, lr[b]) for b in F.OPTS]] if a == "rmsprop" else
                      [[(b, lr[b]) for b in F.OPTS if b != "rmsprop"], [("rmsprop", lr["rmsprop"])]])
            jobs += [(a, lr[a], bs, d, F.STEPS, F.STEPS) for bs in groups]
    return jobs


def cell_keys(job):
    a, lra, bs, d, s1, s2 = job
    return [F.grid_key(a, lra, b, lrb, d, s1, s2) for b, lrb in bs]


def grid(args):
    lr = selected(args.records)
    draws = protocol.DRAWS[:args.draws] if args.draws else protocol.DRAWS
    run_multi(grid_jobs(lr, draws), F.run_cell, cell_keys, args.out / "grid.jsonl",
              args.workers, "grid")


# --------------------------------------------------------------------------- report

def per_draw(have, a, b, lr):
    """{column: (draws,) recall} of one cell."""
    out = {c: [] for c, _ in COLUMNS}
    for d in protocol.DRAWS:
        r = have[F.grid_key(a, lr[a], b, lr[b], d)]
        rec = {int(k): v for k, v in r["recall"].items()}
        for c, levels in COLUMNS:
            out[c].append(np.mean([rec[m] for m in levels]))
    return {c: np.array(v) for c, v in out.items()}


def compare(x, y):
    """x - y over paired draws: mean difference, (wins of x, wins of y, ties), p."""
    d = x - y
    p, pos, neg = H.sign_test(list(d))
    return dict(diff=float(d.mean()), wins=pos, losses=neg, ties=len(d) - pos - neg, p=p,
                resolved=p < 0.05)


def results(rdir):
    """Everything the report prints, as data (the tests read this)."""
    st = records(rdir, "steps")
    have = records(rdir, "grid")
    pk = picks(st)
    lr = {s: pk[s][0] for s in F.OPTS}
    cells = {(a, b): per_draw(have, a, b, lr) for a in F.OPTS for b in F.OPTS}
    mean = {k: {c: float(v.mean()) for c, v in cols.items()} for k, cols in cells.items()}
    finite = all(r["finite"] for r in have.values())
    tests = {}
    for c, _ in COLUMNS:                                    # tab:hopfield-dynamics
        for a, b in itertools.combinations(F.OPTS, 2):
            tests[("diag", c, a, b)] = compare(cells[(a, a)][c], cells[(b, b)][c])
    for (a, b) in cells:                                    # the grid against heat flow
        for c in ("7", "10"):
            if (a, b) != ("gd", "gd"):
                tests[("vs_heat", c, a, b)] = compare(cells[(a, b)][c], cells[("gd", "gd")][c])
            if a != "gd":                                   # phase 1 matters at fixed phase 2
                tests[("phase1", c, a, b)] = compare(cells[(a, b)][c], cells[("gd", b)][c])
    return dict(lr=lr, picks=pk, mean=mean, tests=tests, finite=finite)


def report(args):
    R = results(args.records)
    lr, mean, T = R["lr"], R["mean"], R["tests"]
    md, tex = ["# Appendix E.3: the dynamics in each phase of retrieval", ""], []

    md += ["## tab:hopfield-steps (each dynamics in both phases)", "",
           "| dynamics | lr | eta_x | eta_z | beta / beta1 | beta2 | eps_x | eps_z | rungs (lr: selection recall) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in F.OPTS:
        f = F.paper_form(s, lr[s])
        lr_s, edge, rungs = R["picks"][s]
        eps = f"{f['eps_x']:g} | {f['eps_z']:.3g}" if "eps_x" in f else "- | -"
        md.append(f"| {F.NAME[s]} | {lr_s:g}{' EDGE' if edge else ''} | {f['eta_x']:.3g} | "
                  f"{f['eta_z']:.3g} | {f.get('beta', '-')} | {f.get('beta2', '-')} | {eps} | "
                  + ", ".join(f"{x:g}: {'n/f' if v is None else f'{v:.3f}'}" for x, v in rungs) + " |")
        tex.append(f"{F.NAME[s]} & ${_tex(f['eta_x'])}$ & ${_tex(f['eta_z'], 3)}$ & "
                   f"{_texc(f.get('beta'))} & {_texc(f.get('beta2'))} & "
                   f"{'$10^{-8}$' if 'eps_x' in f else '--'} \\\\")

    md += ["", "## tab:hopfield-dynamics (the grid's diagonal; mean recall over 30 draws)", "",
           "| dynamics | " + " | ".join(c for c, _ in COLUMNS) + " |",
           "|---|" + "---|" * len(COLUMNS)]
    tex.append("")
    for s in F.OPTS:
        md.append(f"| {F.NAME[s]} | " + " | ".join(f"{mean[(s, s)][c]:.3f}" for c, _ in COLUMNS) + " |")
        tex.append(f"{F.NAME[s]} & " + " & ".join(f"${mean[(s, s)][c]:.3f}$" for c, _ in COLUMNS) + " \\\\")
    md += ["", "Sign tests between the dynamics, per column (row - column: mean difference, "
           "wins/losses/ties, p):", ""]
    for c, _ in COLUMNS:
        md.append(f"- {c}: " + "; ".join(
            f"{a} - {b} {t['diff']:+.4f} ({t['wins']}/{t['losses']}/{t['ties']}, p {t['p']:.2g})"
            f"{' RESOLVED' if t['resolved'] else ''}"
            for (k, cc, a, b), t in T.items() if k == "diag" and cc == c))

    md += ["", "## tab:hopfield-phase-grid (rows: phase 1, columns: phase 2)", "",
           "| phase 1 | " + " | ".join(f"{F.NAME[b]}, 7" for b in F.OPTS) + " | "
           + " | ".join(f"{F.NAME[b]}, 10" for b in F.OPTS) + " |", "|---|" + "---|" * 8]
    tex.append("")
    for a in F.OPTS:
        vals = [mean[(a, b)][c] for c in ("7", "10") for b in F.OPTS]
        md.append(f"| {F.NAME[a]} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
        tex.append(f"{F.NAME[a]} & " + " & ".join(f"${v:.3f}$" for v in vals) + " \\\\")
    for kind, title in (("vs_heat", "every cell against heat flow in both phases"),
                        ("phase1", "every cell against heat flow in phase 1, same phase 2")):
        md += ["", f"Sign tests, {title} (cell - reference):", ""]
        for (k, c, a, b), t in T.items():
            if k == kind:
                md.append(f"- {F.NAME[a]} / {F.NAME[b]}, {c} flips: {t['diff']:+.4f} "
                          f"({t['wins']}/{t['losses']}/{t['ties']}, p {t['p']:.2g})"
                          f"{' RESOLVED' if t['resolved'] else ''}")
    md += ["", f"Every recorded state finite: {R['finite']}.", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(md) + "\n")
    (args.out / "report.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))
    print(f"-> {args.out / 'report.md'}, {args.out / 'report.tex'}")
    return R


def _tex(v, digits=None):
    if v >= 1e-3:
        return f"{v:g}"
    m, e = f"{v:.{digits or 3}e}".split("e")
    return f"{float(m):.{(digits or 3) - 1}f}\\times10^{{{int(e)}}}"


def _texc(v):
    return "--" if v is None else f"${v:g}$"


# ---------------------------------------------------------------------------- check

def check(args):
    work = args.out / "check"
    shipped_steps, shipped_grid = records(args.records, "steps"), records(args.records, "grid")
    lr = selected(args.records)
    d = protocol.DRAWS[0]
    sel = [("adam", lr["adam"], F.STEPS)]
    cells = [("gd", lr["gd"], [("gd", lr["gd"]), ("adam", lr["adam"])], d, F.STEPS, F.STEPS),
             ("momentum", lr["momentum"], [("momentum", lr["momentum"])], d, F.STEPS, F.STEPS),
             ("adam", lr["adam"], [("adam", lr["adam"])], d, F.STEPS, F.STEPS),
             ("rmsprop", lr["rmsprop"], [("rmsprop", lr["rmsprop"])], d, F.STEPS, F.STEPS),
             ("adam", lr["adam"], [("rmsprop", lr["rmsprop"])], d, F.STEPS, F.STEPS)]
    t0 = time.perf_counter()
    got = run_multi(sel, F.run_select, lambda j: [F.steps_key(*j)], work / "steps.jsonl",
                    args.workers, "check: step selection")
    got |= run_multi(cells, F.run_cell, cell_keys, work / "grid.jsonl", args.workers,
                     "check: grid cells")
    bad = 0
    keys = [F.steps_key(*j) for j in sel] + [k for j in cells for k in cell_keys(j)]
    for k in keys:
        old = shipped_steps.get(k) or shipped_grid.get(k)
        diff = [f for f in old if got[k].get(f) != old[f]]
        bad += bool(diff)
        print(f"  {k:52s} {got[k].get('engine', 'library'):8s} "
              f"{'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
    ok = bad == 0
    print(f"CHECK {'PASSED' if ok else 'FAILED'}: {len(keys) - bad} of {len(keys)} records "
          f"reproduce ({time.perf_counter() - t0:.0f} s)")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--draws", type=int, default=None,
                    help="only the first N held-out draws -- a smoke test, not a result")
    args = ap.parse_args(argv)
    H.single_thread()
    ok = True
    for stage in args.stages:
        if stage == "steps":
            steps(args)
        elif stage == "grid":
            grid(args)
        elif stage == "report":
            report(args)
        elif stage == "check":
            ok &= check(args)
        else:
            sys.exit(f"unknown stage {stage!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
