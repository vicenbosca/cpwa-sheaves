"""The digit experiments' protocol: cue sets, seeds and outcomes (Appendix E.2).

    held-out set   draws 59200-59229; each draw holds 100 cues per level m = 1..10, made by
                   flip_cues with seed 100000 + draw, so within a draw the sources are the
                   same at every level and the flip sets are nested
    classical      one asynchronous descent per cue, unit order seeded 300000 + draw (a
                   fresh generator for every level)
    recall         a cue is recalled when sgn(x) equals its source on every pixel
    committed      exactly one |z_k| above c, and the read-out is the source
"""

from __future__ import annotations

import numpy as np
import torch

from . import engine, patterns

DT = torch.float64
DRAWS = tuple(range(59200, 59230))
CUE_SEED, CLASSICAL_SEED = 100000, 300000
LEVELS = tuple(range(1, 11))
B = 100
WATCH = 650                     # the trace figure's cue: 7 flips of digit 5 (see `watched`)


def heldout(X, draw, m):
    """100 cues at m flips: (cues (100, N), sources (100,))."""
    return patterns.flip_cues(X, m, B, seed=CUE_SEED + draw)


def heldout_draw(X, draw, levels=LEVELS):
    """Every level of one draw stacked: (cues (100 L, N), sources, levels)."""
    parts = [heldout(X, draw, m) for m in levels]
    cues = torch.cat([c for c, _ in parts])
    src = torch.cat([s for _, s in parts])
    lev = torch.as_tensor(np.repeat(levels, B))
    return cues, src, lev


def watched(X):
    """The traced cue: row 50 of the 7-flip set of `corrupt(X, 7, trials=10, seed=0)`.
    Returns (cue (1, N), source)."""
    cues, src = patterns.corrupt(X, 7, trials=10, seed=0)
    i = WATCH - 600
    return cues[i:i + 1], int(src[i])


def hits(X, bits, src):
    """Exact recall per cue."""
    return (bits == X[src]).all(1)


def committed(X, bits, z, src, cap):
    """Exactly one |z_k| > c, and the read-out is the source."""
    return ((z.abs() > cap).sum(1) == 1) & hits(X, bits, src)


def draw_recall(mem, draw, *, classical=("projection",)):
    """Recall of one held-out draw, per level: the sheaf under the heat-flow protocol
    (the batched engine), the nearest-pattern and MAP decoders (ties split) and the
    classical rules. Returns {m: {key: fraction}}."""
    X = mem.X
    cues, src, lev = heldout_draw(X, draw)
    hit = hits(X, engine.retrieve(mem, cues).bits, src)
    out = {}
    for m in LEVELS:
        sel = lev == m
        ref = patterns.references(X, cues[sel], src[sel], m)
        row = dict(sheaf=float(hit[sel].double().mean()), nn=float(ref["nn"].mean()),
                   map=float(ref["map"].mean()))
        for rule in classical:
            got = patterns.classical_retrieve(X, cues[sel], rule, seed=CLASSICAL_SEED + draw)
            row[rule] = float(hits(X, got, src[sel]).double().mean())
        out[m] = row
    return out


def spread(values):
    """Mean and the 10th / 90th percentiles across draws (numpy's linear interpolation)."""
    v = np.asarray(values, dtype=float)
    p10, p90 = np.percentile(v, [10, 90])
    return dict(mean=float(v.mean()), p10=float(p10), p90=float(p90))


def summarize(rows):
    """{key: {m: spread over draws}} from a list of draw_recall results."""
    keys = rows[0][LEVELS[0]].keys()
    return {k: {m: spread([r[m][k] for r in rows]) for m in LEVELS} for k in keys}
