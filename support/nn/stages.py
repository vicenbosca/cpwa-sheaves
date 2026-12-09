"""The selection stages of protocol.py -- rank, screen, report -- one code path for both tasks.

Each stage stores its result in <out>/picks.json under [task][stage]: `screen` reads the rank
ladders and `report` the screen picks.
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
    """The collapse test, on a task that rejects collapsed runs."""
    return A.collapsed if P.ARCS[arc]["reject_collapse"] else None


def _band(spec, which, limit):
    """A seed band, cut to its first `limit` seeds if given."""
    band = list(spec["bands"][which])
    return band[:limit] if limit else band


def _name(arch, arm):
    return f"{arch}|{arm}"


def _show(arc, arch, arm, cell):
    """A cell as step sizes: "stalk / map", or "adam lr" for the control."""
    if arm == P.CONTROL:
        return f"{P.CONTROL_OPT} {cell[0]:g}"
    dt = P.ARCS[arc]["archs"][arch][1]
    stalk, map_lr = P.absolute_rates(dt, *cell)
    return f"{stalk:g} / {map_lr:g}"


def _mult(arm, cell):
    """A cell as grid multiples: "x30/x100", or "lr 0.1" for the control."""
    return f"lr {cell[0]:g}" if arm == P.CONTROL else f"x{cell[0]:g}/x{cell[1]:g}"


def _at_edge(arch, arm, cell):
    """The axes on which `cell` is at an end of its grid."""
    grid = P.cells(arch, arm)
    axes = ["lr"] if arm == P.CONTROL else ["stalk", "map"]
    return [ax for i, ax in enumerate(axes)
            if cell[i] in (min(c[i] for c in grid), max(c[i] for c in grid))]


# ---------------------------------------------------------------------- picks file

def load_picks(out):
    p = pathlib.Path(out) / "picks.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_picks(out, arc, stage, data):
    """Store `data` as [arc][stage] of <out>/picks.json; returns it."""
    p = pathlib.Path(out) / "picks.json"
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


# --------------------------------------------------------------------------- rank

def rank(arc, *, workers, path, out, limit=None):
    """Each arm's ladder: every cell of its grid on the first rank seed (30-48 cells per
    method at one hidden layer, 25-40 at two, 7 for the control), then the best LADDER on
    all five rank seeds, re-ordered by median score. Returns {arch|arm: {"ladder",
    "rank_score"}}."""
    spec = P.ARCS[arc]
    band = _band(spec, "rank", limit)
    print(f"\n{'=' * 78}\nRank: {arc}, seeds {band[0]}-{band[-1]}\n{'=' * 78}")
    reject = _reject(arc)

    jobs = [A.arm_job(arc, arch, arm, c, band[0])
            for arch in P.ARCHS for arm in P.ARMS
            for c in P.cells(arch, arm)]
    have = _run(jobs, f"rank grid {arc} on seed {band[0]}", workers, path)

    shortlist = {}
    for arch in P.ARCHS:
        for arm in P.ARMS:
            scored = {}
            for c in P.cells(arch, arm):
                j = A.arm_job(arc, arch, arm, c, band[0])
                vals, _ = H.cell(have, [j], key=A.key, field="score", reject=reject)
                rough = H.roughness((have.get(A.key(j)) or {}).get("train_curve"))
                spiky = spec["reject_rough"] and (rough is None or rough > P.ROUGH_CAP)
                scored[tuple(c)] = vals[0] if vals and not spiky else None
            shortlist[_name(arch, arm)] = P.ladder(scored)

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
            ordered = P.ladder(scored)
            print(f"    {arm:11s}" + (
                ", ".join(f"{_mult(arm, c)}->{scored[c]:.4f}" for c in ordered)
                if ordered else "(every cell had an unusable run)"))
            picks[_name(arch, arm)] = {
                "ladder": [list(c) for c in ordered],
                "rank_score": scored[ordered[0]] if ordered else None,
            }
    return save_picks(out, arc, "rank", picks)


# -------------------------------------------------------------------------- screen

def screen(arc, *, workers, path, out, limit=None):
    """Each arm's pick from its ladder, by the screen rules of protocol.py. Returns
    {arch|arm: {"cell", "screen_median", "rounds", "interior", "health", "at_edge"}}."""
    spec = P.ARCS[arc]
    band = _band(spec, "screen", limit)
    ladders = need(out, arc, "rank")
    print(f"\n{'=' * 78}\nScreen: {arc}, {len(band)} seeds {band[0]}-{band[-1]}; no unusable "
          f"run,\n  and a median training roughness of at most {P.ROUGH_CAP} decades"
          + ("" if spec["reject_rough"] else " (printed, not enforced)")
          + f"\n{'=' * 78}")
    reject = _reject(arc)
    picks = {}

    for arch in P.ARCHS:
        for arm in P.ARMS:
            name = _name(arch, arm)
            cells = [tuple(x) for x in ladders[name]["ladder"]]
            # the whole ladder in one batch, which keeps every worker busy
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
                print(f"  {name}: no cell passed the screen")
                picks[name] = {"cell": None}
                continue
            med, pos, c, interior = chosen
            picks[name] = {"cell": list(c), "screen_median": med, "rounds": pos + 1,
                           "interior": interior, "health": health,
                           "at_edge": _at_edge(arch, arm, c)}
            if not interior:
                print(f"    {name}: no passing cell stops within 80% of the budget; "
                      f"taking the best of them")
            if picks[name]["at_edge"]:
                print(f"    {name}: the pick is at the {'/'.join(picks[name]['at_edge'])} "
                      f"end of its grid -- widen the grid")
    return save_picks(out, arc, "screen", picks)


def _healthy_pick(arc, arch, arm, passing, workers, path):
    """The best of `passing` (protocol.pick) with no unusable run on protocol.HEALTH_SEEDS,
    and its health record; (None, None) if there is none."""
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
        print(f"    {_name(arch, arm)} {_mult(arm, cand[2])}: rejected, "
              f"{sum(bad.values())}/{len(js)} unusable on seeds {P.HEALTH_SEEDS} {bad}")
        passing.remove(cand)
    return None, None


# -------------------------------------------------------------------------- report

def report(arc, *, workers, path, out, limit=None):
    """The held-out band at each arm's screen pick and, where it differs, at the paper's
    cell. Returns {arch|arm: {tag: summary}}, tag "both" when the two agree, else "sweep"
    (the pick) and "paper"."""
    spec = P.ARCS[arc]
    band = _band(spec, "report", limit)
    chosen = need(out, arc, "screen")
    print(f"\n{'=' * 78}\nReport: {arc}, held-out seeds {band[0]}-{band[-1]}\n{'=' * 78}")
    reject = _reject(arc)

    wanted = []
    for arch in P.ARCHS:
        for arm in P.ARMS:
            for c in _report_cells(arc, arch, arm, chosen):
                wanted += [A.arm_job(arc, arch, arm, c, s) for s in band]
    have = _run(wanted, f"report {arc} on {len(band)} held-out seeds", workers, path)

    picks = {}
    for arch in P.ARCHS:
        print(f"\n  {arch}  {spec['archs'][arch][0]}   ({spec['criterion']})")
        print(f"    {'arm':11s}{'source':10s}{'rate':>18s}{'median':>9s}"
              f"{'IQR':>19s}{'95% CI':>19s}{'unusable':>9s}{'rough':>7s}{'stop':>7s}")
        for arm in P.ARMS:
            rows = {}
            for c in _report_cells(arc, arch, arm, chosen):
                js = [A.arm_job(arc, arch, arm, c, s) for s in band]
                vals, bad = H.cell(have, js, key=A.key, field="score", reject=reject)
                st, _ = H.cell(have, js, key=A.key, field="stop", reject=reject)
                lo, hi = H.quartiles(vals)
                clo, chi = H.bootstrap(vals)
                tag = ("both" if _agrees(arc, arch, arm, chosen) else
                       "sweep" if list(c) == chosen[_name(arch, arm)]["cell"] else "paper")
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
            picks[_name(arch, arm)] = rows
    return save_picks(out, arc, "report", picks)


def _report_cells(arc, arch, arm, chosen):
    """The screen's pick and the paper's cell, once when they agree (the paper's cell
    alone when the screen picked nothing)."""
    paper = P.paper_cell(arc, arch, arm)
    got = chosen.get(_name(arch, arm), {}).get("cell")
    if got is None:
        return [paper]
    got = tuple(got)
    return [got] if got == paper else [got, paper]


def _agrees(arc, arch, arm, chosen):
    got = chosen.get(_name(arch, arm), {}).get("cell")
    return got is not None and tuple(got) == P.paper_cell(arc, arch, arm)


STAGES = {"rank": rank, "screen": screen, "report": report}
