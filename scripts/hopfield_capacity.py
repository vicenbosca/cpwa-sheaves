#!/usr/bin/env python
"""Appendix E.4: how many random patterns the central-unit sheaf retrieves (fig:hopfield-capacity,
prop:bounded-sublevel and the statements around them).

    python scripts/hopfield_capacity.py <stage> [<stage> ...] [--workers N] [--records DIR]
                                         [--out DIR] [--P 16 64 ...]

Runs (resumable JSONL in --out, default out/hopfield_capacity/):
    select     the per-P selection of (omega, c): both passes of the rule (validity cap 1,
               then 5) on the selection draws 59000-59004 (support/hopfield/capacity.py)
    heldout    each pick on the held-out draws 59200-59229, with the 10x check and per-cue
               arrays
    baselines  the projection and Hebbian rules on the same libraries and cues
    hull       whether 0 lies in conv{xi^k}, exactly, for every held-out library with P > N
    traj       the largest |z_k|, sum_k |z_k| and |x_i| over every step, two draws per P > N

From records (--records DIR, default data/hopfield/capacity/, the shipped records):
    summary    summary.json and baselines_summary.json -> --out
    report     every number the appendix quotes -> --out/report.md
    figures    fig_hopfield_capacity -> figures/
    replay     the selection re-derived from the records: both passes, every pick

Verification (training, about two minutes):
    check      re-run a held-out draw (P = 64, with the 10x check), one selection cell (its
               rank and 10x runs), one baseline draw per rule, the P = 64 hull row and one
               trajectory, and compare every field with the shipped records
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


from support import harness as H                      # noqa: E402
from support.hopfield import capacity as C            # noqa: E402

DATA = ROOT / "data" / "hopfield" / "capacity"
OUT = ROOT / "out" / "hopfield_capacity"
FILES = ("select", "heldout", "baselines", "traj")


def records(rdir, name):
    """{key: record} of <name>.jsonl in a run directory, or <name>.jsonl.gz shipped."""
    rdir = pathlib.Path(rdir)
    plain = rdir / f"{name}.jsonl"
    return H.load(plain if plain.exists() else rdir / f"{name}.jsonl.gz")


def load_json(rdir, name):
    return json.loads((pathlib.Path(rdir) / name).read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    print(f"  -> {path}")


# ------------------------------------------------------------------------------- runs

def select(args):
    path = args.out / "select.jsonl"
    exts = {P: {} for P in args.P}
    for cmax in C.PASSES:
        for rnd in (0, 1):
            while True:
                have = H.load(path)
                jobs = [j for P in args.P for j in C.todo(have, P, exts[P], cmax)]
                if not jobs:
                    break
                H.run(jobs, f"select cap {cmax} round {rnd}", args.workers, path,
                      key=lambda j: j["key"], fn=C.run_one)
            if rnd == 0:
                have = H.load(path)
                exts = {P: C.extend(have, P, exts[P], cmax)[0] for P in args.P}
    have = H.load(path)
    write(args.out / "picks.json", {f"n25|capwall|{P}": C.final(have, P) for P in args.P})


def heldout(args):
    picks = load_json(args.out if (args.out / "picks.json").exists() else args.records,
                      "picks.json")
    jobs = [C.job(P, picks[f"n25|capwall|{P}"]["pick"], d, cont=True, cues_out=True)
            for P in args.P for d in C.HELDOUT]
    H.run(jobs, "held out", args.workers, args.out / "heldout.jsonl",
          key=lambda j: j["key"], fn=C.run_one)


def baselines(args):
    jobs = [dict(rule=rule, P=P, draw=d, key=C.baseline_key(rule, P, d))
            for P in args.P for d in C.HELDOUT for rule in C.RULES]
    H.run(jobs, "classical rules", args.workers, args.out / "baselines.jsonl",
          key=lambda j: j["key"], fn=C.baseline_one)


def hull(args):
    rows = {}
    for P in [P for P in C.HULL_PS if P in args.P]:
        t0 = time.time()
        rows[str(P)] = C.hull_row(P)
        print(f"  P {P}: 0 in conv in {rows[str(P)]['inside']} of 30 ({time.time() - t0:.0f}s)")
    write(args.out / "hull.json", dict(rows=rows))


def traj(args):
    picks = load_json(args.out if (args.out / "picks.json").exists() else args.records,
                      "picks.json")
    jobs = [C.traj_job(P, picks[f"n25|capwall|{P}"]["pick"], d)
            for P in C.HULL_PS if P in args.P for d in C.TRAJ_DRAWS]
    H.run(jobs, "trajectory bounds", args.workers, args.out / "traj.jsonl",
          key=lambda j: j["key"], fn=C.traj_one)


# ------------------------------------------------------------------------ from records

def summaries(rdir):
    ho = records(rdir, "heldout")
    picks = load_json(rdir, "picks.json")
    hull_rows = load_json(rdir, "hull.json")
    traj_recs = list(records(rdir, "traj").values())
    summ = C.capacity_summary(ho, picks, hull_rows, traj_recs)
    base = C.baselines_summary(list(records(rdir, "baselines").values()), summ["cells"])
    return summ, base


def summary(args):
    summ, base = summaries(args.records)
    write(args.out / "summary.json", summ)
    write(args.out / "baselines_summary.json", base)


def numbers(summ, base):
    """The quoted numbers, as a dict (tests/test_paper_hopfield_capacity.py reads it)."""
    cells = summ["cells"]
    row = lambda P: cells[f"n25|capwall|{P}"]                                   # noqa: E731
    gap = {P: row(P)["nn"]["mean"] - row(P)["recall"]["mean"] for P in C.PS}
    proj = {P: base["rows"][f"projection|{P}"]["recall"]["mean"] for P in C.PS}
    heb = {P: base["rows"][f"hebbian|{P}"]["recall"]["mean"] for P in C.PS}
    hull_rows = summ["hull"]["rows"]
    return dict(
        picks={P: row(P)["pick"] for P in C.PS},
        recall={P: row(P)["recall"]["mean"] for P in C.PS},
        p_half=summ["p_c"]["capwall"][1], p_half_nearest=summ["p_c"]["nearest"][1],
        max_gap_to_nearest=max(gap.values()), gap_at=max(gap, key=gap.get),
        zmax_median={P: row(P)["zmax_median"] for P in C.PS},
        absx_mean={P: row(P)["absx_mean"] for P in C.PS},
        collapsed={P: row(P)["collapsed"] for P in C.PS},
        projection=proj, hebbian=heb, hebbian_max=base["hebbian_max_mean"],
        projection_rank={P: base["rows"][f"projection|{P}"]["rank"] for P in C.PS},
        projection_max_abs_w={P: base["rows"][f"projection|{P}"]["max_abs_w"] for P in C.PS},
        hull_inside={int(P): r["inside"] for P, r in hull_rows.items()},
        traj_max=dict(zmax=max(t["zmax"] for t in summ["traj"]),
                      z1max=max(t["z1max"] for t in summ["traj"]),
                      xmax=max(t["xmax"] for t in summ["traj"])),
        changed_worst={P: row(P)["changed_worst_draw"] for P in C.PS})


def report(args):
    summ, base = summaries(args.records)
    n = numbers(summ, base)
    cells = summ["cells"]
    L = ["# Capacity of the central-unit sheaf (N = 25, 5 flipped pixels)", "",
         "30 held-out draws x 100 cues per P; mean [10th, 90th percentile] across draws.", "",
         "| P | omega, c | sheaf | nearest | MAP | projection | Hebbian | sheaf - nearest "
         "(w/l/t, p) | committed | changed (worst) | median max abs z | mean abs x |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for P in C.PS:
        r = cells[f"n25|capwall|{P}"]
        t = summ["tests"][f"n25|{P}|capwall-nearest"]
        L.append(f"| {P} | {r['pick']['omega']:g}, {r['pick']['c']:g} | {r['recall']['mean']:.3f} "
                 f"[{r['recall']['p10']:.3f}, {r['recall']['p90']:.3f}] | {r['nn']['mean']:.3f} | "
                 f"{r['map']['mean']:.3f} | {n['projection'][P]:.3f} | {n['hebbian'][P]:.4f} | "
                 f"{t['mean']:+.4f} ({t['wins']}/{t['losses']}/{t['ties']}, {t['p']:.2g}) | "
                 f"{r['committed']['mean']:.3f} | {r['changed']:.4f} ({r['changed_worst_draw']}) | "
                 f"{r['zmax_median']:.3f} | {r['absx_mean']:.3f} |")
    hr = summ["hull"]["rows"]
    L += ["", f"- Recall reaches 0.5 at P = {n['p_half']:.0f} (log-linear interpolation; nearest "
          f"pattern {n['p_half_nearest']:.0f}).",
          f"- Largest gap below the nearest-pattern decoder: {n['max_gap_to_nearest']:.4f} "
          f"(P = {n['gap_at']}).",
          "- From P = 128 on the code vanishes for most cues and x shrinks: median max |z_k| "
          + ", ".join(f"{P}: {n['zmax_median'][P]:.3f}" for P in C.PS) + "; mean |x_i| "
          + ", ".join(f"{P}: {n['absx_mean'][P]:.3f}" for P in C.PS) + ".",
          f"- Projection rule: {n['projection'][16]:.4f} at P = 16, "
          + ", ".join(f"{n['projection'][P]:.3f}" for P in C.PS[1:]) + " from P = 32; rank of "
          "the library " + ", ".join(f"{P}: {n['projection_rank'][P]}" for P in C.PS)
          + "; largest |W_ij| " + ", ".join(f"{P}: {n['projection_max_abs_w'][P][1]:.2g}"
                                            for P in C.PS) + ".",
          f"- Hebbian rule: largest mean recall {n['hebbian_max']:.4f}.",
          "- 0 in conv{xi^k} (held-out libraries, exact NNLS certificates): "
          + ", ".join(f"P = {P}: {r['inside']}/30" for P, r in hr.items()) + ".",
          f"- Trajectory bounds over every step (2 draws per P > 25): max |z_k| "
          f"{n['traj_max']['zmax']:.3f}, max sum |z_k| {n['traj_max']['z1max']:.3f}, max |x_i| "
          f"{n['traj_max']['xmax']:.3f}."]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {args.out / 'report.md'}")
    return n


def figures(args):
    summ, base = summaries(args.records)
    C.figure(summ, base)
    print("-> figures/fig_hopfield_capacity")


def replay(args):
    have = records(args.records, "select")
    shipped = load_json(args.records, "picks.json")
    ok = True
    for P in args.P:
        (_, x1), (_, x5) = C.history(have, P)
        got = C.final(have, P)
        same = got == shipped[f"n25|capwall|{P}"]
        ok &= same
        print(f"  P {P:5d}: pass 1 extends {x1}, pass 2 {x5}; pick {got['pick']}: "
              f"{'IDENTICAL to the recorded pick' if same else 'DIFFERS'}")
    print("REPLAY PASSED" if ok else "REPLAY FAILED")
    return ok


# ---------------------------------------------------------------------------- check

def _cmp(label, new, old, skip=("seconds",)):
    diff = [k for k in old if k not in skip and new.get(k) != old[k]]
    print(f"  {label:55s} {'identical' if not diff else 'DIFFERS in ' + ', '.join(diff)}")
    return not diff


def check(args):
    from support.hopfield import capacity as C_  # noqa: F401  (workers import it)
    work = args.out / "check"
    work.mkdir(parents=True, exist_ok=True)
    picks = load_json(args.records, "picks.json")
    ok = True
    t0 = time.time()
    sel, ho = records(args.records, "select"), records(args.records, "heldout")
    cell = picks["n25|capwall|64"]["pick"]
    jobs = [C.job(64, cell, C.HELDOUT[0], cont=True, cues_out=True),
            C.job(64, cell, C.SELECT[0], cont=False), C.job(64, cell, C.SELECT[0], cont=True)]
    have = H.run(jobs, "check runs", args.workers, work / "runs.jsonl",
                 key=lambda j: j["key"], fn=C.run_one)
    for j in jobs:
        ok &= _cmp(j["key"], have[j["key"]], (ho | sel)[j["key"]])
    base = records(args.records, "baselines")
    for rule in C.RULES:
        k = C.baseline_key(rule, 32, C.HELDOUT[0])
        ok &= _cmp(k, C.baseline_one(dict(rule=rule, P=32, draw=C.HELDOUT[0])), base[k])
    row = C.hull_row(64)
    want = load_json(args.records, "hull.json")["rows"]["64"]
    ok &= _cmp("hull P = 64 (30 libraries)", row, want)
    tj = C.traj_job(32, picks["n25|capwall|32"]["pick"], C.HELDOUT[0])
    ok &= _cmp(tj["key"], C.traj_one(tj), records(args.records, "traj")[tj["key"]])
    print(f"CHECK {'PASSED' if ok else 'FAILED'} ({time.time() - t0:.0f}s)")
    return ok


# ------------------------------------------------------------------------------ CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--records", type=pathlib.Path, default=DATA)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--P", type=int, nargs="+", default=list(C.PS))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    H.single_thread()
    ok = True
    stages = {"select": select, "heldout": heldout, "baselines": baselines, "hull": hull,
              "traj": traj, "summary": summary, "report": report, "figures": figures}
    for stage in args.stages:
        if stage in stages:
            stages[stage](args)
        elif stage == "replay":
            ok &= replay(args)
        elif stage == "check":
            ok &= check(args)
        else:
            sys.exit(f"unknown stage {stage!r}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
