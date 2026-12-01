"""The summary: what was selected, what it scores, and how the arms compare.

Reads the recorded runs and prints tables. No torch and no training, so a summary can be
re-derived from a JSONL on any machine, and re-reading it costs seconds rather than hours.

The `SHIPPED` block it writes is DERIVED from the held-out measurements every time. A
hand-maintained record of "what we ship" sitting beside the measurement that produced it
drifts from it silently -- and then two halves of one file disagree about which rates are
current.
"""

from __future__ import annotations

import json
import pathlib
import sys

from .. import harness as H
from . import arcs as A
from . import protocol as P
from . import stages as S


def reported_cell(picks, arch, arm, prefer=("both", "sweep", "shipped")):
    """The cell the report measured for this arm, in the caller's order of preference.

    Two callers want opposite things and the default serves the summary: it asks what THIS
    protocol chose, so the paper's cell is the fallback. The figures pass the reverse --
    they exist to put a seed spread around the configuration the paper actually shows,
    and drawing the protocol's cell there would answer a question nobody asked of them.
    """
    rows = picks.get("report", {}).get(f"{arch}|{arm}", {})
    for tag in prefer:
        if tag in rows:
            return tuple(rows[tag]["cell"]), tag
    return None, None


# The comparison and the figures both describe the configuration the paper publishes,
# not the one this protocol would pick. That split is deliberate: the operating-points table
# above already prices every cell where the two disagree, so re-litigating it here would say
# the same thing twice while making the one thing a reader wants to check -- do the
# paper's claims hold up? -- impossible to read off.
AS_PUBLISHED = ("both", "shipped", "sweep")


def _jobs(arc, arch, arm, cellspec, band):
    return [A.arm_job(arc, arch, arm, cellspec, s) for s in band]


# ------------------------------------------------------------- 1. operating points

def operating_points(arc, have, picks, band):
    spec = P.ARCS[arc]
    screened = bool(picks.get("screen"))
    provenance = (
        f"\n  chosen on seeds {spec['bands']['rank'][0]}-{spec['bands']['rank'][-1]}, "
        f"screened on {spec['bands']['screen'][0]}-{spec['bands']['screen'][-1]}, "
        f"reported on {band[0]}-{band[-1]} (held out from both)" if screened else
        f"\n  the rates the paper ships, measured on held-out seeds "
        f"{band[0]}-{band[-1]}. This REPRODUCES\n  them; it does not re-derive them. Run "
        f"`rank` and `screen` for that.")
    print(f"\n{'=' * 96}\nOPERATING POINTS -- {arc}, "
          f"{spec['sections']}\n  criterion: {spec['criterion']}{provenance}\n{'=' * 96}")
    disagree = []
    for arch in P.ARCHS:
        dims, dt = spec["archs"][arch]
        print(f"\n  {arch}  {dims}")
        print(f"    {'arm':11s}{'stalk/pattern':>14s}{'map lr':>10s}{'shape':>22s}"
              f"{'median':>9s}{'IQR':>19s}{'unusable':>9s}{'rough':>7s}   paper")
        for arm in P.ARMS:
            c, tag = reported_cell(picks, arch, arm)
            if c is None:
                print(f"    {arm:11s}(not reported -- run `report`)")
                continue
            r = picks["report"][f"{arch}|{arm}"][tag]
            ship = P.shipped_cell(arc, arch, arm)
            same = tuple(c) == ship
            if not same:
                disagree.append((arch, arm, c, ship))
            if arm == P.CONTROL:
                stalk, map_lr, shape = None, c[0], P.CONTROL_OPT
            else:
                stalk, map_lr = P.absolute_rates(dt, *c)
                shape = "".join(f" {k}={v}" for k, v in P.MAP_HPARAMS[arm].items()) or "-"
            lo, hi = r["iqr"]
            note = (("same" if screened else "as shipped") if same else
                    "DIFFERS: ships " + _rate_text(arc, arch, arm, ship))
            print(f"    {arm:11s}{'-' if stalk is None else format(stalk, 'g'):>14s}"
                  f"{map_lr:>10g}{shape:>22s}{r['median']:>9.4f}"
                  f"{f'{lo:.4f}-{hi:.4f}':>19s}{r['unusable']:>9d}"
                  f"{'-' if r['roughness'] is None else format(r['roughness'], '.2f'):>7s}"
                  f"   {note}")
    if screened:
        _disagreement_note(arc, picks, disagree)
    return disagree


def _rate_text(arc, arch, arm, cellspec):
    if arm == P.CONTROL:
        return f"{P.CONTROL_OPT} {cellspec[0]:g}"
    dt = P.ARCS[arc]["archs"][arch][1]
    stalk, map_lr = P.absolute_rates(dt, *cellspec)
    return f"{stalk:g}/{map_lr:g}"


def _disagreement_note(arc, picks, disagree):
    if not disagree:
        print("\n  Every cell this protocol selects is the one the paper ships.")
        return
    print(f"\n  {len(disagree)} cell(s) where this protocol prefers something else. Both "
          f"were measured on the\n  held-out band above, so the cost of the difference is "
          f"readable rather than asserted:")
    for arch, arm, got, ship in disagree:
        rows = picks["report"][f"{arch}|{arm}"]
        a, b = rows.get("sweep"), rows.get("shipped")
        if not (a and b):
            continue
        ratio = b["median"] / a["median"] if a["median"] else float("nan")
        print(f"    {arch} {arm:9s} protocol {_rate_text(arc, arch, arm, got):>16s} "
              f"-> {a['median']:.4f}   paper "
              f"{_rate_text(arc, arch, arm, ship):>16s} -> {b['median']:.4f}"
              f"   ({ratio:.2f}x)")
    print("  The paper's rates stand: this reports the disagreement, it does not "
          "apply it.")


# ---------------------------------------------------------------- 2. the comparison

def comparison(arc, have, picks, band):
    """Every arm against every other, paired by seed, at one architecture and task."""
    spec = P.ARCS[arc]
    reject = A.collapsed if spec["reject_collapse"] else None
    need = H.wins_needed(len(band))
    power = (f"a two-sided sign test needs {need} of {len(band)} to reach p < 0.05"
             if need is not None else
             f"NO number of wins out of {len(band)} can reach p < 0.05, so every verdict "
             f"below is about the band, not the effect")
    print(f"\n{'=' * 96}\nMETHOD COMPARISON -- {arc}: the five arms at one architecture, "
          f"paired by seed\n  at the rates the paper publishes, over {len(band)} "
          f"held-out initializations\n  {power}\n{'=' * 96}")
    out = {}
    for arch in P.ARCHS:
        cells = {arm: reported_cell(picks, arch, arm, AS_PUBLISHED)[0]
                 for arm in P.ARMS}
        if any(c is None for c in cells.values()):
            print(f"\n  {arch}: incomplete -- run `report` first")
            continue
        meds = {}
        for arm in P.ARMS:
            vals, _ = H.cell(have, _jobs(arc, arch, arm, cells[arm], band),
                             key=A.key, field="score", reject=reject)
            meds[arm] = H.median(vals)
        order = sorted(meds, key=meds.get)
        print(f"\n  {arch}  {spec['archs'][arch][0]}")
        print("    ranking by median: " + "  <  ".join(
            f"{a} {meds[a]:.4f}" for a in order))

        # `2nd/1st` is the loser's median over the winner's, so it reads as "how much
        # worse" -- the sign test says whether the gap is real, this says whether it matters
        print(f"\n    {'pair':26s}{'wins':>10s}{'p':>9s}{'2nd/1st':>9s}"
              f"{'95% CI on the difference':>28s}   verdict")
        rows = {}
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                r = H.paired(have, _jobs(arc, arch, a, cells[a], band),
                             _jobs(arc, arch, b, cells[b], band),
                             key=A.key, field="score", reject=reject)
                if r is None:
                    continue
                # `a` is the lower-median arm, so wins for `a` are pairs where b is higher
                a_wins = r["n"] - r["b_better"]
                lo, hi = r["ci"]
                verdict = ("resolved" if r["p"] < 0.05 and r["resolved"] else
                           "resolved (sign only)" if r["p"] < 0.05 else
                           "not resolved")
                rows[f"{a} vs {b}"] = {"a_wins": a_wins, "n": r["n"], "p": r["p"],
                                       "ratio": r["ratio_median"], "ci": r["ci"],
                                       "verdict": verdict, "dropped": r["dropped"]}
                ratio = r["ratio_median"]
                print(f"    {a + ' beats ' + b:26s}{f'{a_wins}/{r["n"]}':>10s}"
                      f"{('<0.0001' if r['p'] < 1e-4 else format(r['p'], '.4f')):>9s}"
                      f"{'-' if ratio is None else format(ratio, '.2f'):>9s}"
                      f"{f'{lo:+.4f} to {hi:+.4f}':>28s}   {verdict}")
        out[arch] = {"medians": meds, "order": order, "pairs": rows}
    return out


# ----------------------------------------------------------- 3. stalk-rate agreement

def agreement(arc, picks):
    """Did the four methods independently choose the same stalk rate? Reported, not imposed.

    A rate shared across the arms is what would let "the spread belongs to the map flow"
    be said at all -- so it is worth knowing, and worth NOT enforcing. Imposing one
    confounds the very comparison it is meant to control: at one depth the rule that picks
    a shared rate lands on a tie whose two members trade which method pays.
    """
    print(f"\n{'=' * 96}\nSTALK-RATE AGREEMENT -- {arc} (a diagnostic; each method chose "
          f"over both axes freely)\n{'=' * 96}")
    out = {}
    for arch in P.ARCHS:
        dt = P.ARCS[arc]["archs"][arch][1]
        chosen = {}
        for m in P.METHODS:
            c, _ = reported_cell(picks, arch, m)
            if c is not None:
                chosen[m] = P.absolute_rates(dt, *c)[0]
        if not chosen:
            continue
        distinct = sorted(set(chosen.values()))
        out[arch] = {"per_method": chosen, "shared": len(distinct) == 1}
        note = (f"all four chose {distinct[0]:g} per pattern"
                if len(distinct) == 1 else
                "they SPLIT: " + ", ".join(f"{m} {v:g}" for m, v in chosen.items()))
        print(f"  {arch}: {note}")
    return out


# -------------------------------------------------------------- 4. the shipped block

def shipped_block(arc, picks, comparisons, agree, band):
    """What this run would ship, derived from the held-out measurements. Never hand-edited."""
    spec = P.ARCS[arc]
    rates, held = {}, {}
    for arch in P.ARCHS:
        dt = spec["archs"][arch][1]
        for arm in P.ARMS:
            c, tag = reported_cell(picks, arch, arm)
            if c is None:
                continue
            name = f"{arch}|{arm}"
            if arm == P.CONTROL:
                rates[name] = {"optimizer": P.CONTROL_OPT, "lr": c[0]}
            else:
                stalk, map_lr = P.absolute_rates(dt, *c)
                rates[name] = {"hidden_mult": c[0], "map_mult": c[1],
                               "stalk_per_pattern": stalk, "map_lr": map_lr,
                               "hparams": P.MAP_HPARAMS[arm]}
            r = picks["report"][name][tag]
            held[name] = {k: r[k] for k in ("median", "iqr", "ci", "unusable", "n",
                                            "roughness", "stop")}
            rates[name]["ships_in_the_paper"] = (
                tuple(c) == P.shipped_cell(arc, arch, arm))
    return {"arc": arc, "sections": spec["sections"], "steps": spec["steps"],
            "every": spec["every"], "criterion": spec["criterion"],
            "bands": {k: [v[0], v[-1]] for k, v in spec["bands"].items()},
            "report_seeds": [band[0], band[-1]], "n_report": len(band),
            "rejects_roughness": spec["reject_rough"],
            "rejects_collapse": spec["reject_collapse"],
            "rates": rates, "held_out": held,
            "comparison": comparisons, "stalk_agreement": agree}


# --------------------------------------------------------------------- entry point

def summary(arc, *, out, path, **_):
    have = H.load(path)
    picks = S.load_picks(out).get(arc, {})
    if not picks.get("report"):
        sys.exit(f"no report for {arc} in {S.picks_path(out)} -- run `report` first")
    design = list(P.ARCS[arc]["bands"]["report"])
    # the DESIGN is what has to be powered -- checked here rather than after the fact,
    # because a band too small to resolve anything makes every "not resolved" a statement
    # about the band
    H.assert_powered(len(design))
    recorded = {r["seed"] for r in have.values() if "seed" in r}
    band = [s for s in design if s in recorded]
    if len(band) < len(design):
        print(f"!! only {len(band)} of the {len(design)} report seeds are recorded. "
              f"{H.wins_needed(len(design))} of {len(design)} are needed for p < 0.05, so "
              f"nothing below is a result until the band is complete.")
    band = band or design

    operating_points(arc, have, picks, band)
    comparisons = comparison(arc, have, picks, band)
    agree = agreement(arc, picks)
    block = shipped_block(arc, picks, comparisons, agree, band)
    dest = pathlib.Path(out) / f"shipped_{arc}.json"
    dest.write_text(json.dumps(block, indent=2, sort_keys=True) + "\n")
    print(f"\n  -> {dest}")
    return block
