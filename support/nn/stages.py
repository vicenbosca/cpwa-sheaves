"""The four stages, generic over the arc: gate, rank, screen, report.

Nothing here is task-specific. What differs between the paper's two arcs is declared
in `protocol.ARCS` and executed by `arcs.run_one`, so both arcs are selected by literally
the same code -- which is the point. Where they legitimately differ (an early-stopped
criterion has an interior-stop test and a fixed-budget one does not) the difference is one
flag read from the arc, not a second copy of the stage.

Stage order matters and is enforced: `screen` needs `rank`'s ladders, `report` needs
`screen`'s picks. Each stage writes its result into one picks file so a later stage, or a
later session, can pick up from it.
"""

from __future__ import annotations

import json
import pathlib
import sys

from .. import harness as H
from . import arcs as A
from . import protocol as P


def _run(jobs, label, workers, path):
    return H.run(jobs, label, workers, path, key=A.key, fn=A.run_one)


def _reject(arc):
    """The collapse predicate, where the arc rejects on it."""
    return A.collapsed if P.ARCS[arc]["reject_collapse"] else None


def _band(spec, which, limit):
    """A seed band, truncated for a smoke test. `limit=None` is the real band."""
    band = list(spec["bands"][which])
    return band[:limit] if limit else band


def _name(arch, arm):
    return f"{arch}|{arm}"


def _show(arc, arch, arm, cellspec):
    """A cell as the rates it means, so a table reads in the paper's units."""
    if arm == P.CONTROL:
        return f"{P.CONTROL_OPT} {cellspec[0]:g}"
    dt = P.ARCS[arc]["archs"][arch][1]
    stalk, map_lr = P.absolute_rates(dt, *cellspec)
    return f"{stalk:g} / {map_lr:g}"


def _mult(arm, cellspec):
    return f"lr {cellspec[0]:g}" if arm == P.CONTROL else \
        f"x{cellspec[0]:g}/x{cellspec[1]:g}"


def _at_edge(arc, arch, arm, cellspec):
    """Which axes of this cell sit at the end of their grid, if any."""
    grid = [tuple(c) for c in P.cells(arc, arch, arm)]
    axes = ["lr"] if arm == P.CONTROL else ["stalk", "map"]
    return [ax for i, ax in enumerate(axes)
            if cellspec[i] in (min(c[i] for c in grid), max(c[i] for c in grid))]


# ---------------------------------------------------------------------- picks file

def picks_path(out):
    return pathlib.Path(out) / "picks.json"


def load_picks(out):
    p = picks_path(out)
    return json.loads(p.read_text()) if p.exists() else {}


def save_picks(out, arc, stage, data):
    p = picks_path(out)
    all_picks = load_picks(out)
    all_picks.setdefault(arc, {})[stage] = data
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(all_picks, indent=2, sort_keys=True) + "\n")
    print(f"  -> {stage} picks written to {p}")
    return data


def need(out, arc, stage):
    got = load_picks(out).get(arc, {}).get(stage)
    if not got:
        sys.exit(f"no `{stage}` picks for {arc} -- run `{stage}` first")
    return got


def chosen_cells(arc, out):
    """(cell per arm, whether a screen chose them).

    With no screen on file there is nothing to compare the paper against, so the report
    measures the paper's OWN rates on the held-out band. That is the cheap path: it
    reproduces the published numbers without re-deriving them, and says which it did.
    """
    chosen = load_picks(out).get(arc, {}).get("screen")
    if chosen:
        return chosen, True
    return {_name(arch, arm): {"cell": list(P.shipped_cell(arc, arch, arm))}
            for arch in P.ARCHS for arm in P.ARMS}, False


# --------------------------------------------------------------------------- gate

def gate(arc, *, workers, path, out, **_):
    """Reproduce what the paper prints, at its own seed, before anything else runs.

    A harness that cannot land these numbers is not measuring what the paper measured,
    so every later number would be about a different experiment. This is the only stage
    that can fail the whole run.
    """
    spec = P.ARCS[arc]
    print(f"\n{'=' * 78}\nGATE: {arc} sections {spec['sections']}, seed "
          f"{P.FIGURE_SEED} -- reproducing the paper's printed numbers\n{'=' * 78}")
    jobs = [A.arm_job(arc, arch, arm, P.shipped_cell(arc, arch, arm), P.FIGURE_SEED)
            for arch in P.ARCHS for arm in P.ARMS]
    have = _run(jobs, f"gate {arc}", workers, path)

    fields = (("train", 4), ("test", 4)) if not spec["early_stop"] else \
             (("score", 4), ("acc", 3), ("stop", 0), ("test", 4))
    bad = []
    for arch in P.ARCHS:
        print(f"\n  {arch}  {spec['archs'][arch][0]}")
        print("    " + f"{'arm':11s}{'rate':>18s}"
              + "".join(f"{n:>12s}" for n, _ in fields))
        for arm in P.ARMS:
            cellspec = P.shipped_cell(arc, arch, arm)
            rec = have.get(A.key(A.arm_job(arc, arch, arm, cellspec, P.FIGURE_SEED)))
            want = P.SEED42[arc][arch][arm]
            cells, flags = [], []
            for (fname, dp), w in zip(fields, want):
                g = None if rec is None else rec.get(fname)
                ok = g is not None and round(g, dp) == round(w, dp)
                flags.append(ok)
                cells.append(f"{'-' if g is None else format(g, f'.{dp}f')}"
                             + ("" if ok else f"!={w:.{dp}f}"))
            if not all(flags):
                bad.append(f"{arch} {arm}")
            print(f"    {arm:11s}{_show(arc, arch, arm, cellspec):>18s}"
                  + "".join(f"{c:>12s}" for c in cells)
                  + ("" if all(flags) else "   MISMATCH"))
    if bad:
        sys.exit(f"\nGATE FAILED for {', '.join(bad)}. The harness does not reproduce "
                 f"the paper, so nothing downstream would be about the same "
                 f"experiment. Check the torch version and that runs are single-threaded.")
    print(f"\n  gate passed: all {len(jobs)} arms match the paper to the printed "
          f"precision")
    return save_picks(out, arc, "gate", {"seed": P.FIGURE_SEED, "passed": True})


# --------------------------------------------------------------------------- rank

def rank(arc, *, workers, path, out, limit=None, **_):
    """Shortlist a ladder per arm: the whole grid on one seed, then the top few on all five.

    One seed for the first cut is a cost decision -- the grid is 27 cells per depth for
    the methods -- and it is why the ladder is only a SHORTLIST. What actually chooses is
    the screen, on thirty seeds. Every arm, control included, goes through both phases, so
    no arm's candidates rest on less evidence than another's.
    """
    spec = P.ARCS[arc]
    band = _band(spec, "rank", limit)
    print(f"\n{'=' * 78}\nRANK {arc} on seeds {band[0]}-{band[-1]}\n{'=' * 78}")
    reject = _reject(arc)

    jobs = [A.arm_job(arc, arch, arm, c, band[0])
            for arch in P.ARCHS for arm in P.ARMS
            for c in P.cells(arc, arch, arm)]
    have = _run(jobs, f"rank grid {arc} on seed {band[0]}", workers, path)

    shortlist = {}
    for arch in P.ARCHS:
        for arm in P.ARMS:
            scored = {}
            for c in P.cells(arc, arch, arm):
                j = A.arm_job(arc, arch, arm, c, band[0])
                vals, _ = H.cell(have, [j], key=A.key, field="score", reject=reject)
                rough = H.roughness((have.get(A.key(j)) or {}).get("train_curve"))
                spiky = spec["reject_rough"] and (rough is None or rough > P.ROUGH_CAP)
                scored[tuple(c)] = vals[0] if vals and not spiky else None
            shortlist[_name(arch, arm)] = P.ladder(scored, keep=P.LADDER)

    jobs = [A.arm_job(arc, arch, arm, c, s)
            for arch in P.ARCHS for arm in P.ARMS
            for c in shortlist[_name(arch, arm)] for s in band[1:]]
    have = _run(jobs, f"rank runoff {arc} on {len(band)} seeds", workers, path)

    picks = {}
    for arch in P.ARCHS:
        print(f"\n  {arch}")
        for arm in P.ARMS:
            scored = {}
            for c in shortlist[_name(arch, arm)]:
                js = [A.arm_job(arc, arch, arm, c, s) for s in band]
                vals, bad = H.cell(have, js, key=A.key, field="score", reject=reject)
                scored[tuple(c)] = None if bad or not vals else H.median(vals)
            ordered = P.ladder(scored, keep=P.LADDER)
            print(f"    {arm:11s}" + (
                ", ".join(f"{_mult(arm, c)}->{scored[c]:.4f}" for c in ordered)
                if ordered else "(every candidate failed on a ranking seed)"))
            picks[_name(arch, arm)] = {
                "ladder": [list(c) for c in ordered],
                "rank_score": scored[ordered[0]] if ordered else None,
            }
    return save_picks(out, arc, "rank", picks)


# -------------------------------------------------------------------------- screen

def screen(arc, *, workers, path, out, limit=None, **_):
    """Reject the unstable cells on thirty fresh seeds, then rank the survivors.

    Zero tolerance for a run that fails or collapses -- those are catastrophic and binary.
    Roughness is continuous and seed-varying, so it is tested on the band's median. And a
    cell that survives all of that still has to be healthy on the seeds the paper draws:
    a constraint, applied after the ranking rather than as part of it.
    """
    spec = P.ARCS[arc]
    band = _band(spec, "screen", limit)
    ladders = need(out, arc, "rank")
    H.check_seed_covered([band, P.HEALTH_SEEDS], P.FIGURE_SEED)
    print(f"\n{'=' * 78}\nSCREEN {arc} on {len(band)} seeds {band[0]}-{band[-1]}: zero "
          f"failures,\n  and a median training roughness under {P.ROUGH_CAP} decades"
          + ("" if spec["reject_rough"] else " (MEASURED here, not enforced)")
          + f"\n{'=' * 78}")
    reject = _reject(arc)
    picks = {}

    for arch in P.ARCHS:
        for arm in P.ARMS:
            name = _name(arch, arm)
            cells = [tuple(x) for x in ladders[name]["ladder"]]
            # the whole ladder in one batch: every cell is screened whatever the others do,
            # so there is nothing to stop early for, and one pool keeps the workers full
            # instead of draining at each cell's tail
            have = _run([A.arm_job(arc, arch, arm, c, s) for c in cells for s in band],
                        f"screen {arc} {name}, {len(cells)} cells x {len(band)} seeds",
                        workers, path)
            passing = []
            for pos, c in enumerate(cells):
                js = [A.arm_job(arc, arch, arm, c, s) for s in band]
                vals, bad = H.cell(have, js, key=A.key, field="score", reject=reject)
                n_bad = sum(bad.values())
                rough = H.median_roughness(have, js, key=A.key)
                spiky = rough is None or rough > P.ROUGH_CAP
                fails = n_bad or (spiky and spec["reject_rough"])
                interior = True
                if spec["early_stop"]:
                    stops, _ = H.cell(have, js, key=A.key, field="stop", reject=reject)
                    interior = bool(stops) and H.median(stops) <= 0.8 * spec["steps"]
                print(f"  {name:14s}{_mult(arm, c):16s}"
                      f"{f'{n_bad}/{len(js)} unusable':>18s}"
                      f"{f'  roughness {rough:.2f}' if rough is not None else '  roughness -':>18s}"
                      f"{'  censored' if not interior else '':10s}"
                      f"   {'FAILS' if fails else 'PASS'}")
                if not fails:
                    passing.append((H.median(vals), pos, c, interior))

            chosen, health = _healthy_pick(arc, arch, arm, passing, workers, path)
            if chosen is None:
                print(f"  {name}: NO CANDIDATE SURVIVED the screen")
                picks[name] = {"cell": None}
                continue
            med, pos, c, interior = chosen
            picks[name] = {"cell": list(c), "screen_median": med, "rounds": pos + 1,
                           "interior": interior, "health": health,
                           "at_edge": _at_edge(arc, arch, arm, c)}
            if not interior:
                print(f"    {name}: nothing that passed turns around inside the budget; "
                      f"taking the best one, whose stop is censored")
            if picks[name]["at_edge"]:
                print(f"    {name}: the chosen cell sits at the "
                      f"{'/'.join(picks[name]['at_edge'])} grid edge -- widen the grid")
    return save_picks(out, arc, "screen", picks)


def _healthy_pick(arc, arch, arm, passing, workers, path):
    """The best survivor that is also healthy on the seeds the paper draws.

    Disjoint bands stop selection contaminating reporting; they are not a reason to never
    test the seed the published figure is drawn on. A cell can screen cleanly on thirty
    seeds and still collapse on that one, so this is a constraint -- checked after the
    ranking, never folded into it.
    """
    passing = list(passing)
    reject = _reject(arc)
    while passing:
        cand = P.pick(passing)
        js = [A.arm_job(arc, arch, arm, cand[2], s) for s in P.HEALTH_SEEDS]
        have = _run(js, f"health {arc} {_name(arch, arm)} {_mult(arm, cand[2])} on "
                        f"seeds {P.HEALTH_SEEDS}", workers, path)
        vals, bad = H.cell(have, js, key=A.key, field="score", reject=reject)
        health = {"seeds": list(P.HEALTH_SEEDS), "unusable": sum(bad.values()),
                  "median": H.median(vals) if vals else None}
        if not bad:
            return cand, health
        print(f"    {_name(arch, arm)} {_mult(arm, cand[2])}: rejected -- "
              f"{sum(bad.values())}/{len(js)} unusable on the paper's own seeds {bad}")
        passing.remove(cand)
    return None, None


# -------------------------------------------------------------------------- report

def report(arc, *, workers, path, out, limit=None, **_):
    """The held-out band. Also runs the SHIPPED cell wherever the screen chose another.

    Reporting both is what lets the summary say "the protocol prefers X, the paper
    ships Y, and here is what each costs" instead of quietly replacing one with the other.
    """
    spec = P.ARCS[arc]
    band = _band(spec, "report", limit)
    chosen, screened = chosen_cells(arc, out)
    print(f"\n{'=' * 78}\nREPORT {arc} on the held-out seeds {band[0]}-{band[-1]}"
          f"\n{'=' * 78}")
    if not screened:
        print("  no screen on file: reporting the rates the paper ships. Run `rank` "
              "and `screen`\n  first to have this protocol choose its own and compare.")
    reject = _reject(arc)

    wanted = []
    for arch in P.ARCHS:
        for arm in P.ARMS:
            for c in _both_cells(arc, arch, arm, chosen):
                wanted += [A.arm_job(arc, arch, arm, c, s) for s in band]
    have = _run(wanted, f"report {arc} on {len(band)} held-out seeds", workers, path)

    picks = {}
    for arch in P.ARCHS:
        print(f"\n  {arch}  {spec['archs'][arch][0]}   ({spec['criterion']})")
        print(f"    {'arm':11s}{'source':10s}{'rate':>18s}{'median':>9s}"
              f"{'IQR':>19s}{'95% CI':>19s}{'unusable':>9s}{'rough':>7s}{'stop':>7s}")
        stops = {}
        for arm in P.ARMS:
            rows = {}
            for c in _both_cells(arc, arch, arm, chosen):
                js = [A.arm_job(arc, arch, arm, c, s) for s in band]
                vals, bad = H.cell(have, js, key=A.key, field="score", reject=reject)
                st, _ = H.cell(have, js, key=A.key, field="stop", reject=reject)
                lo, hi = H.quartiles(vals)
                clo, chi = H.bootstrap(vals)
                # `both` where the protocol chose exactly what the paper ships;
                # otherwise `sweep` for the protocol's cell and `shipped` for the
                # paper's, so the summary can price the difference
                tag = ("both" if _agrees(arc, arch, arm, chosen) else
                       "sweep" if list(c) == chosen[_name(arch, arm)]["cell"] else
                       "shipped")
                rows[tag] = {"cell": list(c), "median": H.median(vals),
                             "iqr": [lo, hi], "ci": [clo, chi],
                             "unusable": sum(bad.values()), "n": len(vals),
                             "roughness": H.median_roughness(have, js, key=A.key),
                             "stop": H.median(st) if st else None}
                r = rows[tag]
                print(f"    {arm:11s}{tag:10s}{_show(arc, arch, arm, c):>18s}"
                      f"{r['median']:>9.4f}"
                      f"{f'{lo:.4f}-{hi:.4f}':>19s}{f'{clo:.4f}-{chi:.4f}':>19s}"
                      f"{r['unusable']:>9d}"
                      f"{'-' if r['roughness'] is None else format(r['roughness'], '.2f'):>7s}"
                      f"{'-' if r['stop'] is None else format(int(r['stop']), 'd'):>7s}")
                if tag != "shipped":
                    stops[arm] = r["stop"]
            picks[_name(arch, arm)] = rows
        if spec["early_stop"]:
            H.check_interior(stops, spec["steps"], label=arch)
    return save_picks(out, arc, "report", picks)


def _both_cells(arc, arch, arm, chosen):
    """The screened cell and the shipped one -- one entry when they agree."""
    ship = P.shipped_cell(arc, arch, arm)
    got = chosen.get(_name(arch, arm), {}).get("cell")
    if got is None:
        return [ship]
    got = tuple(got)
    return [got] if got == ship else [got, ship]


def _agrees(arc, arch, arm, chosen):
    got = chosen.get(_name(arch, arm), {}).get("cell")
    return got is not None and tuple(got) == P.shipped_cell(arc, arch, arm)


STAGES = {"gate": gate, "rank": rank, "screen": screen, "report": report}
