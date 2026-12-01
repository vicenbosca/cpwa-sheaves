"""The held-out digit results (main text and Appendix E.2): one draw of 1000 cues, and the
per-level statistics over the 30 draws.

`per_draw(mem, draw)` runs the heat-flow protocol on draw `draw` of the held-out set
(protocol.heldout_draw: 100 cues at each of 1..10 flipped pixels) one gd step at a time --
the same run as protocol.draw_recall's, since gd keeps no state between steps -- and
records, per level:

    heat        recall of the sheaf: sgn(x) equals the source on every pixel
    nn, nn_strict, map   the nearest-pattern decoder with ties split / a tie counted as a
                miss, and the MAP decoder (patterns.references)
    projection, hebbian  one asynchronous descent of the classical network per cue, unit
                order seeded 300000 + draw (a fresh generator per rule and level)
    committed   exactly one |z_k| > c and the read-out is the source (protocol.committed);
                committed_other counts committed cues whose coordinate past the cap is not
                the source's (expected none)
    changed10, recall10   read-outs changed, and recall, after phase 2 is continued to ten
                times its length (18000 more gd steps)
    last        the last phase-2 step at which any cue's read-out changed (0 if never)
    absx        mean |x_i| at the end; zmin1 / zmin_end the most negative z_k during phase 1
                and at the end
"""

from __future__ import annotations

import numpy as np
import torch

from .. import harness as H
from . import engine, patterns, protocol

DT = torch.float64
LR, STEPS = 0.02, 2000
CONT = 10
CAP = 0.35                      # c, in z units
KEYS = ("heat", "nn", "nn_strict", "map", "projection", "hebbian", "committed", "absx",
        "changed10", "recall10")


def run_traced(mem, cues):
    """The heat-flow protocol one gd step at a time. Returns (x, h, stats): stats holds the
    most negative z over every phase-1 state, per cue, and the last phase-2 step at which
    the cue's read-out changed (0 if never)."""
    with torch.no_grad():
        x = cues.to(DT).clone()
        h = torch.zeros(len(x), mem.d, dtype=DT)
        zmin1 = torch.zeros(len(x), dtype=DT)
        for _ in range(STEPS):
            x, h = engine.phase(mem, x, h, free_x=False, optimizer="gd", lr=LR, steps=1)
            zmin1 = torch.minimum(zmin1, h.min(1).values / mem.s)
        bits = engine.read(x)
        last = torch.zeros(len(x), dtype=torch.long)
        for t in range(1, STEPS + 1):
            x, h = engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=LR, steps=1)
            new = engine.read(x)
            last[(new != bits).any(1)] = t
            bits = new
    return x, h, dict(zmin1=zmin1, last=last)


def per_draw(mem, draw, cap=CAP):
    """Every statistic of one held-out draw, per level (see the module docstring)."""
    X = mem.X
    cues, src, lev = protocol.heldout_draw(X, draw)
    x, h, st = run_traced(mem, cues)
    bits = engine.read(x)
    z = h / mem.s
    hit = protocol.hits(X, bits, src)
    one = (z.abs() > cap).sum(1) == 1
    com = one & hit
    com_other = com & (z.abs().argmax(1) != src)
    x10, _ = engine.continue_flow(mem, x.clone(), h.clone(), lr=LR, steps=(CONT - 1) * STEPS)
    changed = (engine.read(x10) != bits).any(1)
    rec = dict(draw=draw, levels={})
    for m in protocol.LEVELS:
        sel = lev == m
        rf = patterns.references(X, cues[sel], src[sel], m)
        cl = {rule: float(protocol.hits(X, patterns.classical_retrieve(
                  X, cues[sel], rule, seed=protocol.CLASSICAL_SEED + draw), src[sel])
                  .double().mean())
              for rule in ("projection", "hebbian")}
        rec["levels"][m] = dict(
            heat=float(hit[sel].double().mean()), nn=float(rf["nn"].mean()),
            nn_strict=float(rf["nn_strict"].mean()), map=float(rf["map"].mean()), **cl,
            committed=float(com[sel].double().mean()), committed_other=int(com_other[sel].sum()),
            absx=float(x[sel].abs().mean()), changed10=float(changed[sel].double().mean()),
            recall10=float(protocol.hits(X, engine.read(x10[sel]), src[sel]).double().mean()),
            last=int(st["last"][sel].max()), zmin1=float(st["zmin1"][sel].min()),
            zmin_end=float(z[sel].min()))
    return rec


def run_draw(draw):
    """Worker entry: the central unit at the paper's constants, one held-out draw."""
    torch.set_num_threads(1)
    rec = per_draw(engine.central(patterns.digits()), draw)
    rec["key"] = f"heldout|d{draw}"
    return rec


def levels(rec):
    """A record's levels keyed by int (JSON stores the keys as strings)."""
    return {int(m): v for m, v in rec["levels"].items()}


def statistics(rows):
    """Per level over the draws: mean and 10th/90th percentiles of each KEYS entry, the
    paired sheaf - nearest difference with its sign test (ties dropped), and the totals
    and extremes of the counts."""
    out = {}
    for m in protocol.LEVELS:
        L = [levels(r)[m] for r in rows]
        o = {k: protocol.spread([l[k] for l in L]) for k in KEYS}
        diff = [l["heat"] - l["nn"] for l in L]
        p, wins, losses = H.sign_test(diff)
        o["diff_nn"] = dict(mean=float(np.mean(diff)), wins=wins, losses=losses,
                            ties=len(diff) - wins - losses, p=p)
        o["committed_other"] = sum(l["committed_other"] for l in L)
        o["changed10_cues"] = sum(round(protocol.B * l["changed10"]) for l in L)
        o["last"] = max(l["last"] for l in L)
        o["zmin1"] = min(l["zmin1"] for l in L)
        o["zmin_end"] = min(l["zmin_end"] for l in L)
        out[m] = o
    return out
