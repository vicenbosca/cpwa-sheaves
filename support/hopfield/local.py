"""The distributed-hub sheaf (Appendix E.5): one hub per pixel, hubs joined by springs.

Pixel i is joined only to its own hub, which holds h_i = s z_i, through the central unit's
maps: (x_i, lam |x_i|) on the pixel side and (sum_k xi^k_i z_k, lam) on the hub side. Hubs
u, w joined in the spring graph carry the map sqrt(tau) id on z at both ends, i.e. the
energy (tau / 2) ||z_u - z_w||^2. Every hub has the central unit's capped and wall anchors
at 1 / N of the weights, so at consensus (every z_i = z) the energy is the central unit's
with the full weights. The paper's constants (not stated in the text): omega 4.20812 in
total, c 0.25, zeta 10, lam 0.05, tau 30, and s 2.26, which sets the hub's step to
lr / s^2 under one step size lr.

Two spring graphs: the 7 x 5 pixel grid, and the grid rewired by degree-preserving
double-edge swaps -- (a, b), (c, d) -> (a, d), (c, b), ten accepted swaps per edge,
rejecting self-loops, multi-edges and any swap that disconnects the graph -- seeded
61100 + draw, one graph per draw.

`HubMemory` is the explicit-gradient engine (engine.retrieve runs it through its `grads`);
`build` / `library_retrieve` are the same memory as a CellularSheaf through sheaf.infer.
The hubs are stored flat: h has shape (B, N P).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap, infer
from sheaf import hopfield as SH

from . import engine, patterns, protocol

DT = torch.float64
ROWS, COLS = patterns.ROWS, patterns.COLS
N = ROWS * COLS
OMEGA, CAP, TAU, S = 4.20812, 0.25, 30.0, 2.26
ZETA, LAM = SH.ZETA, SH.LAM
REWIRE_SEED = 61100                    # + draw


# ------------------------------------------------------------------------------ graphs

def grid_edges(rows=ROWS, cols=COLS):
    return [tuple(e) for e in Graph.grid(rows, cols).edges]


def connected(edges, n=N):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, todo = {0}, deque([0])
    while todo:
        for w in adj[todo.popleft()]:
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return len(seen) == n


def rewire_edges(seed, swaps_per_edge=10):
    """Degree-preserving double-edge swaps from the grid: (a,b),(c,d) -> (a,d),(c,b),
    rejecting self-loops, multi-edges and any swap that disconnects the graph."""
    rng = np.random.default_rng(seed)
    edges = [tuple(sorted(e)) for e in grid_edges()]
    have = set(edges)
    done, target = 0, swaps_per_edge * len(edges)
    while done < target:
        i, j = rng.choice(len(edges), 2, replace=False)
        (a, b), (c, d) = edges[i], edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        e1, e2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if a == d or c == b or e1 == e2 or e1 in have or e2 in have:
            continue
        trial = list(edges)
        trial[i], trial[j] = e1, e2
        if not connected(trial):
            continue
        have -= {edges[i], edges[j]}
        have |= {e1, e2}
        edges = trial
        done += 1
    return edges


def arm_edges(arm, draw):
    """The spring graph of an arm: "grid", or "rewire" (one graph per draw)."""
    if arm == "grid":
        return grid_edges()
    if arm == "rewire":
        return rewire_edges(REWIRE_SEED + draw)
    raise ValueError(arm)


def laplacian(edges, n=N):
    L = torch.zeros(n, n, dtype=DT)
    for a, b in edges:
        L[a, a] += 1
        L[b, b] += 1
        L[a, b] -= 1
        L[b, a] -= 1
    return L


# ------------------------------------------------------------------------------ memory

@dataclass
class HubMemory:
    """Library X (P, n), springs on `edges` (pairs of hub indices), and one hub's anchors
    (engine.Anchor, weights already per hub, in h units)."""
    X: torch.Tensor
    edges: tuple
    anchors: tuple = ()
    lam: float = LAM
    s: float = S
    tau: float = TAU

    def __post_init__(self):
        self.L = laplacian(self.edges, self.n)

    P = property(lambda self: self.X.shape[0])
    n = property(lambda self: self.X.shape[1])
    d = property(lambda self: self.n * self.P)

    def consensus(self, h):
        """The mean hub value over the pixels, (B, P)."""
        return h.reshape(h.shape[0], self.n, self.P).mean(1)

    def _pred(self, h):
        w = h.reshape(h.shape[0], self.n, self.P) / self.s
        return torch.einsum("bvp,pv->bv", w, self.X)

    def grads(self, x, h, *, need_x=True):
        s, B = self.s, h.shape[0]
        r = x - self._pred(h)                                           # (B, n)
        gz = -(1 / s) * r[..., None] * self.X.T[None]                   # (B, n, P)
        lap = torch.einsum("vw,bwp->bvp", self.L, h.reshape(B, self.n, self.P))
        gz = gz + (self.tau / s ** 2) * lap
        gz = gz.reshape(B, self.d)
        for a in self.anchors:
            gz = gz + engine.anchor_grad(a, h, s)
        if not need_x:
            return None, gz
        gx = r * (x != 0).to(DT) + self.lam ** 2 * (x.abs() - 1) * torch.sign(x)
        return gx, gz


def memory(X, edges):
    """The distributed hub storing the rows of X on the spring graph `edges`."""
    n = X.shape[1]
    return HubMemory(X.to(DT), tuple(map(tuple, edges)),
                     (engine.capped(OMEGA / n / S, CAP * S), engine.wall(ZETA / n)))


# ------------------------------------------------------------------- the library build

def build(mem):
    """The memory as a CellularSheaf: pixels 0..n-1, hubs n..2n-1, then each hub's cap
    and wall anchors (stubborn, at 0). Edges: pixel-hub, springs, anchors. Returns
    (sheaf, cost)."""
    n, P, s = mem.n, mem.P, mem.s
    data = [(v, n + v) for v in range(n)]
    springs = [(n + a, n + b) for a, b in mem.edges]
    edges, edge_dims = data + springs, [2] * n + [P] * len(springs)
    maps, cost = [], {}
    nxt = 2 * n
    for v in range(n):
        for a in mem.anchors:
            if a.kind == "capped":
                cost[len(edges)] = L1Potential()
                maps.append(SH.capped_map(P, a.weight, a.cap))
            else:
                maps.append(SH.wall_map(P, a.weight, s))
            edges.append((n + v, nxt))
            edge_dims.append(P)
            nxt += 1
    graph = Graph(nxt, edges, stubborn=range(2 * n, nxt))
    sheaf = CellularSheaf(graph, [1] * n + [P] * n + [P] * (nxt - 2 * n), edge_dims)
    for v in range(n):
        sheaf.source_maps[v] = SH.pixel_map(mem.lam)
        sheaf.target_maps[v] = SH.code_map(mem.X[:, v], mem.lam, s)
    k = mem.tau ** 0.5 / s
    for e in range(n, n + len(springs)):
        sheaf.source_maps[e] = RestrictionMap(P, P, identity=True, scale=k)
        sheaf.target_maps[e] = RestrictionMap(P, P, identity=True, scale=k)
    for i, m in enumerate(maps):
        e = n + len(springs) + i
        sheaf.source_maps[e] = m
        sheaf.target_maps[e] = RestrictionMap(P, P, identity=True)
    return sheaf, cost


def library_retrieve(mem, cues, *, steps=engine.STEPS):
    """The heat-flow protocol through sheaf.infer. Returns (x, h) at the end."""
    sheaf, cost = build(mem)
    n, P, B = mem.n, mem.P, cues.shape[0]
    xs = ([cues[:, v:v + 1].to(DT).clone() for v in range(n)]
          + [torch.zeros(B, P, dtype=DT) for _ in range(n)]
          + [torch.zeros(B, P, dtype=DT) for _ in range(sheaf.graph.n_vertices - 2 * n)])
    flow = dict(optimizer="gd", lr=engine.LR, steps=steps)
    xs = infer(sheaf, xs, free=list(range(n, 2 * n)), cost=cost, **flow).x
    xs = infer(sheaf, xs, free=list(range(2 * n)), cost=cost, **flow).x
    return torch.cat(list(xs[:n]), dim=-1), torch.cat(xs[n:2 * n], dim=-1)


# ------------------------------------------------------------------------- held out

def key(job):
    return f"heldout|{job['arm']}|d{job['draw']}"


def run_draw(job):
    """One held-out draw (1000 cues, 1-10 flips) under heat flow on arm `job["arm"]`.

    Per level: recall; committed (protocol.committed, on the consensus code); mean |x_i| at
    the end. Also the largest deviation of a hub from the consensus."""
    torch.set_num_threads(1)
    t0 = time.time()
    X = patterns.digits()
    mem = memory(X, arm_edges(job["arm"], job["draw"]))
    cues, src, lev = protocol.heldout_draw(X, job["draw"])
    r = engine.retrieve(mem, cues)
    x, h, bits = r.x, r.h, r.bits
    z = mem.consensus(h) / mem.s
    hit = protocol.hits(X, bits, src)
    com = protocol.committed(X, bits, z, src, CAP)
    P = X.shape[0]
    spread = float((h.reshape(len(x), N, P) / mem.s - z[:, None]).abs().max())
    levels = {str(m): dict(recall=float(hit[lev == m].double().mean()),
                           committed=float(com[lev == m].double().mean()),
                           absx=float(x[lev == m].abs().mean())) for m in protocol.LEVELS}
    return dict(job, key=key(job), levels=levels, spread=spread,
                finite=bool(torch.isfinite(x).all()), seconds=time.time() - t0)
