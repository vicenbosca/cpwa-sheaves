"""The window sheaf (Appendix E.5): compositional images glued through shared pixels.

THE TASK. Images on a 7 x 9 canvas are built from TILES: a tile is three 7-pixel columns
(left boundary, middle, right boundary), and consecutive tiles share a boundary column, so
an image of T = 4 tiles has 2T + 1 = 9 columns. A grammar of 8 tiles over 3 boundary
columns defines the LANGUAGE: every tile sequence whose neighbours agree on the shared
column. A library holds 20 training images of the language (the stored tilings); the
never-stored tilings are the other images of the language built only from tiles the
training images used at the same position. Library `draw` is redrawn (attempt counter in
the seed) until the language has 60-400 images and at least 20 never-stored ones.

THE WINDOW SHEAF. One hub per tile window (21 pixels), one-hot over the distinct
restrictions of the training images to that window (padded to 8 coordinates with zero
patches, which stay at 0 under the anchors), with the central unit's maps written from those
patches and its capped and wall anchors on every hub. Windows overlap on their boundary
column; each pixel's data edges are weighted 1 / multiplicity (maps scaled by its square
root), so every pixel carries the central unit's weight. The control is the central unit
storing the 20 training images. Both use the constants c = 0.35, zeta = 10, lam = 0.05,
s = 6 and the heat-flow protocol; each tunes its omega (see the script).

THE REFERENCE. The per-window decoder: in every window the nearest dictionary patch (Hamming
distance, the first on a tie); each pixel the sign of its windows' mean, the cue's pixel
where that mean is 0. No dynamics.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import torch

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap, infer
from sheaf import hopfield as SH

from . import engine

DT = torch.float64
ROWS, T = 7, 4                      # 7 x 9 canvas, four tiles
W = 2 * T + 1                       # canvas columns
N = ROWS * W                        # pixels
M_BOUNDARY, K_TILES = 3, 8          # boundary columns, tiles in the grammar
P_TRAIN = 20
LANG_RANGE = (60, 400)
CUES = 100                          # per level per split (stored / never stored)
S, CAP, ZETA, LAM = 6.0, 0.35, 10.0, 0.05
LR, STEPS = 0.02, 2000


# ----------------------------------------------------------------------------- library

def _columns(rng, m, rows, dmin=3):
    """m random +-1 columns, pairwise Hamming >= dmin."""
    while True:
        C = rng.choice([-1.0, 1.0], size=(m, rows))
        d = (C[:, None] != C[None]).sum(-1)
        if (d[np.triu_indices(m, 1)] >= dmin).all():
            return C


def window_pixels(j):
    return np.array([r * W + 2 * j + q for r in range(ROWS) for q in range(3)])


def image(tiles, seq):
    """(N,) image of a tile sequence; consecutive tiles share a boundary column."""
    cols = [tiles[seq[0]][:, 0]]
    for t in seq:
        cols += [tiles[t][:, 1], tiles[t][:, 2]]
    return np.stack(cols, 1).reshape(-1)


def library(draw):
    """One draw's grammar, language, training set and never-stored pool."""
    for attempt in range(1000):
        rng = np.random.default_rng([draw, attempt])
        B = _columns(rng, M_BOUNDARY, ROWS)
        Mid = _columns(rng, K_TILES, ROWS)
        Lb = rng.integers(M_BOUNDARY, size=K_TILES)
        Rb = rng.integers(M_BOUNDARY, size=K_TILES)
        tiles = np.stack([np.stack([B[Lb[t]], Mid[t], B[Rb[t]]], 1) for t in range(K_TILES)])
        lang = [seq for seq in itertools.product(range(K_TILES), repeat=T)
                if all(Rb[a] == Lb[b] for a, b in zip(seq, seq[1:]))]
        if not LANG_RANGE[0] <= len(lang) <= LANG_RANGE[1]:
            continue
        train = sorted(rng.choice(len(lang), P_TRAIN, replace=False).tolist())
        seen = [{lang[i][j] for i in train} for j in range(T)]
        held = [i for i in range(len(lang)) if i not in train
                and all(lang[i][j] in seen[j] for j in range(T))]
        if len(held) < 20:
            continue
        img = np.stack([image(tiles, seq) for seq in lang])
        dicts = [sorted(seen[j]) for j in range(T)]
        return dict(tiles=tiles, lang=lang, images=img, train=train, held=held, dicts=dicts)
    raise RuntimeError(f"no library for draw {draw}")


def cue_set(lib, draw, levels, tag):
    """Per split (stored, never stored) and level, CUES sources drawn uniformly from the
    split's pool with k distinct pixels flipped, generator seeded [draw, tag]. Returns
    (cues, source index into the language, split 0/1, level)."""
    rng = np.random.default_rng([draw, tag])
    out = []
    for sp, pool in enumerate((lib["train"], lib["held"])):
        for k in levels:
            for _ in range(CUES):
                i = int(pool[rng.integers(len(pool))])
                x = lib["images"][i].copy()
                x[rng.choice(N, k, replace=False)] *= -1
                out.append((x, i, sp, k))
    x, i, sp, k = map(np.array, zip(*out))
    return x, i, sp, k


def local_decode(x, dicts, wins):
    """The per-window decoder: per window the nearest dictionary patch (Hamming, first on a
    tie); each pixel the sign of its windows' mean, the input's pixel where that mean is 0."""
    acc = np.zeros_like(x)
    for d, w in zip(dicts, wins):
        ham = (x[:, None, w] != d[None]).sum(-1)
        acc[:, w] += d[ham.argmin(1)]
    return np.where(acc > 0, 1.0, np.where(acc < 0, -1.0, x))


def decode(lib, cues):
    wins = [window_pixels(j) for j in range(T)]
    dicts = [np.stack([lib["tiles"][t].reshape(-1) for t in dic]) for dic in lib["dicts"]]
    return local_decode(cues.astype(float), dicts, wins)


# ------------------------------------------------------------------------------ memory

@dataclass
class WindowMemory:
    """One hub per window: D (Wn, K, 21) the zero-padded dictionary patches, idx (Wn, 21)
    their pixel indices, anchors per hub (engine.Anchor, h units)."""
    D: object
    idx: object
    anchors: tuple
    gamma: float = 1.0
    lam: float = LAM
    s: float = S
    n: int = N

    def __post_init__(self):
        self.Wn, self.K, _ = self.D.shape
        mult = torch.zeros(self.n, dtype=self.D.dtype)
        mult.index_add_(0, self.idx.reshape(-1), torch.ones(self.idx.numel(), dtype=self.D.dtype))
        self.mult = mult
        self.c2 = 1.0 / mult[self.idx]                       # (Wn, 21)

    d = property(lambda self: self.Wn * self.K)

    def _pred(self, h):
        Z = h.reshape(len(h), self.Wn, self.K) / self.s
        return torch.einsum("bwk,wkj->bwj", Z, self.D)

    def energy(self, x, h):
        r = engine._signed(x)[:, self.idx] - self._pred(h)
        e = 0.5 * self.gamma ** 2 * (self.c2 * r ** 2).sum((1, 2))
        e = e + 0.5 * self.lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
        return e + sum(engine.anchor_energy(a, h, self.s) for a in self.anchors)

    def grads(self, x, h, *, need_x=True):
        g2, s = self.gamma ** 2, self.s
        cr = self.c2 * (x[:, self.idx] - self._pred(h))          # (B, Wn, 21)
        gz = -(g2 / s) * torch.einsum("bwj,wkj->bwk", cr, self.D).reshape(len(h), self.d)
        for a in self.anchors:
            gz = gz + engine.anchor_grad(a, h, s)
        if not need_x:
            return None, gz
        gx = torch.zeros_like(x)
        gx.index_add_(1, self.idx.reshape(-1), cr.reshape(len(x), -1))
        gx = g2 * gx * (x != 0).to(x.dtype) + self.lam ** 2 * (x.abs() - 1) * torch.sign(x)
        return gx, gz


def window_memory(lib, omega):
    D = np.zeros((T, K_TILES, 3 * ROWS))
    for j, dic in enumerate(lib["dicts"]):
        for k, t in enumerate(dic):
            D[j, k] = lib["tiles"][t].reshape(-1)           # row-major over (row, col in tile)
    idx = torch.as_tensor(np.stack([window_pixels(j) for j in range(T)]))
    return WindowMemory(torch.as_tensor(D, dtype=DT), idx,
                        (engine.capped(omega / S, CAP * S), engine.wall(ZETA)), lam=LAM)


def central_memory(lib, omega):
    X = torch.as_tensor(lib["images"][lib["train"]], dtype=DT)
    return engine.Memory(X, engine.onehot_decoder(X),
                         (engine.capped(omega / S, CAP * S), engine.wall(ZETA)),
                         gamma=1.0, lam=LAM, s=S)


def heat(mem, cues):
    with torch.no_grad():
        x = cues.clone()
        h = torch.zeros(len(x), mem.d, dtype=DT)
        x, h = engine.phase(mem, x, h, free_x=False, optimizer="gd", lr=LR, steps=STEPS)
        x, h = engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=LR, steps=STEPS)
    return x, h


# --------------------------------------------------------------------- library build

def build(mem):
    """The window memory as a CellularSheaf: pixels 0..N-1, window hubs N..N+Wn-1, then each
    hub's anchors (stubborn). Data edges carry weight sqrt(1 / multiplicity) on both maps.
    Returns (sheaf, cost, anchor stalks)."""
    Wn, K, s, g, lam = mem.Wn, mem.K, mem.s, mem.gamma, mem.lam
    n = mem.n
    data = [(int(mem.idx[w, j]), n + w) for w in range(Wn) for j in range(mem.idx.shape[1])]
    edges, dims = list(data), [2] * len(data)
    maps, cost = [], {}
    nxt = n + Wn
    for w in range(Wn):
        for a in mem.anchors:
            if a.kind == "capped":
                cost[len(edges)] = L1Potential()
                maps.append(SH.capped_map(K, a.weight, a.cap))
            else:
                maps.append(SH.wall_map(K, a.weight, s))
            edges.append((n + w, nxt))
            dims.append(K)
            nxt += 1
    sheaf = CellularSheaf(Graph(nxt, edges, stubborn=range(n + Wn, nxt)),
                          [1] * n + [K] * (nxt - n), dims)
    e = 0
    for w in range(Wn):
        for j in range(mem.idx.shape[1]):
            c = float(mem.c2[w, j]) ** 0.5
            F = RestrictionMap(1, 2, (2,), activation="linear")
            G = RestrictionMap(K, 2, (), activation="linear")
            with torch.no_grad():
                F.layers[0].weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=DT))
                F.layers[0].bias.zero_()
                F.layers[1].weight.copy_(c * torch.tensor([[g, -g], [lam, lam]], dtype=DT))
                F.layers[1].bias.zero_()
                G.layers[0].weight.zero_()
                G.layers[0].weight[0] = c * g * mem.D[w, :, j] / s
                G.layers[0].bias.copy_(torch.tensor([0.0, c * lam], dtype=DT))
            sheaf.source_maps[e] = F.requires_grad_(False)
            sheaf.target_maps[e] = G.requires_grad_(False)
            e += 1
    for i, m in enumerate(maps):
        sheaf.source_maps[len(data) + i] = m
        sheaf.target_maps[len(data) + i] = RestrictionMap(K, K, identity=True)
    return sheaf, cost


def library_retrieve(mem, cues, *, steps=STEPS):
    """The heat-flow protocol through sheaf.infer. Returns (x, h)."""
    sheaf, cost = build(mem)
    B, K, n = len(cues), mem.K, mem.n
    xs = ([cues[:, v:v + 1].clone() for v in range(n)]
          + [torch.zeros(B, K, dtype=DT) for _ in range(sheaf.graph.n_vertices - n)])
    flow = dict(optimizer="gd", lr=LR, steps=steps)
    xs = infer(sheaf, xs, free=list(range(n, n + mem.Wn)), cost=cost, **flow).x
    xs = infer(sheaf, xs, free=list(range(n + mem.Wn)), cost=cost, **flow).x
    return torch.cat(list(xs[:n]), -1), torch.cat(xs[n:n + mem.Wn], -1)


# -------------------------------------------------------------------------------- jobs

def key(job):
    levels = "-".join(map(str, job["levels"]))
    return f"{job['stage']}|{job['arm']}|w{job['omega']:g}|d{job['draw']}|t{job['tag']}|L{levels}"


def run_job(job):
    """Recall per split ("seen" = stored, "heldout" = never stored) and level of one arm
    ("window", "central", or the "decoder") on one library's cues."""
    import time
    torch.set_num_threads(1)
    t0 = time.time()
    lib = library(job["draw"])
    cues, src, sp, k = cue_set(lib, job["draw"], tuple(job["levels"]), job["tag"])
    if job["arm"] == "decoder":
        bits, finite = decode(lib, cues), True
    else:
        mem = (window_memory if job["arm"] == "window" else central_memory)(lib, job["omega"])
        x, _ = heat(mem, torch.as_tensor(cues, dtype=DT))
        bits, finite = engine.read(x).numpy(), bool(torch.isfinite(x).all())
    hit = (bits == lib["images"][src]).all(1)
    recall = {name: {str(kk): float(hit[(sp == s_) & (k == kk)].mean()) for kk in job["levels"]}
              for s_, name in enumerate(("seen", "heldout"))}
    return dict(job, key=key(job), recall=recall, finite=finite, seconds=time.time() - t0)
