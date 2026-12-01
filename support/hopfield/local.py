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

`HubMemory` is the explicit-gradient engine (engine.phase runs it through its `grads`);
`build` / `library_retrieve` are the same memory as a CellularSheaf through sheaf.infer.
The hubs are stored flat: h has shape (B, N P).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap, infer
from sheaf import hopfield as SH

from . import engine, patterns

DT = torch.float64
ROWS, COLS = patterns.ROWS, patterns.COLS
N = ROWS * COLS
OMEGA, CAP, ZETA, LAM, TAU, S = 4.20812, 0.25, 10.0, 0.05, 30.0, 2.26
REWIRE_SEED = 61100                    # + draw
LR, STEPS = 0.02, 2000                 # heat flow, both phases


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


def graph_stats(edges):
    ev = torch.linalg.eigvalsh(laplacian(edges))
    pos = [(v // COLS, v % COLS) for v in range(N)]
    dist = [abs(pos[a][0] - pos[b][0]) + abs(pos[a][1] - pos[b][1]) for a, b in edges]
    return dict(edges=len(edges), lambda2=float(ev[1]), lambda_max=float(ev[-1]),
                adjacent=int(sum(d == 1 for d in dist)), pixel_dist=float(np.mean(dist)),
                connected=connected(edges))


# ------------------------------------------------------------------------------ memory

@dataclass
class HubMemory:
    """Library X (P, n), springs on `edges` (pairs of hub indices), and one hub's anchors
    (engine.Anchor, weights already per hub, in h units)."""
    X: torch.Tensor
    edges: tuple
    anchors: tuple = ()
    gamma: float = 1.0
    lam: float = LAM
    s: float = S
    beta: float = TAU
    L: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self):
        self.springs = [tuple(e) for e in self.edges]
        self.L = laplacian(self.springs, self.n)
        self.A = self.X                                                 # (P, n)

    P = property(lambda self: self.X.shape[0])
    n = property(lambda self: self.X.shape[1])
    d = property(lambda self: self.n * self.P)

    def consensus(self, h):
        """The mean hub value over the pixels, (B, P)."""
        return h.reshape(h.shape[0], self.n, self.P).mean(1)

    def _pred(self, h):
        w = h.reshape(h.shape[0], self.n, self.P) / self.s
        return torch.einsum("bvp,pv->bv", w, self.A)

    def _lap(self, Z):
        return torch.einsum("vw,bwp->bvp", self.L, Z)

    def energy(self, x, h):
        g, lam = self.gamma, self.lam
        data = 0.5 * g ** 2 * ((engine._signed(x) - self._pred(h)) ** 2).sum(-1)
        well = 0.5 * lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
        Z = h.reshape(h.shape[0], self.n, self.P)
        k2 = self.beta * g ** 2 / self.s ** 2
        spring = 0.5 * k2 * torch.einsum("bvp,vw,bwp->b", Z, self.L, Z)
        return (data + well + spring
                + sum(engine.anchor_energy(a, h, self.s) for a in self.anchors))

    def grads(self, x, h, *, need_x=True):
        g2, s, B = self.gamma ** 2, self.s, h.shape[0]
        r = x - self._pred(h)                                           # (B, n)
        gz = -(g2 / s) * r[..., None] * self.A.T[None]                  # (B, n, P)
        gz = gz + (self.beta * g2 / s ** 2) * self._lap(h.reshape(B, self.n, self.P))
        gz = gz.reshape(B, self.d)
        for a in self.anchors:
            gz = gz + engine.anchor_grad(a, h, s)
        if not need_x:
            return None, gz
        gx = g2 * r * (x != 0).to(DT) + self.lam ** 2 * (x.abs() - 1) * torch.sign(x)
        return gx, gz

    def code_hessian(self):
        """The hub block's Hessian from its quadratic parts: data, springs, the wall."""
        g2, s, n, P = self.gamma ** 2, self.s, self.n, self.P
        H = torch.zeros(self.d, self.d, dtype=DT)
        for v in range(n):
            a = self.A[:, v]
            H[v * P:(v + 1) * P, v * P:(v + 1) * P] += (g2 / s ** 2) * torch.outer(a, a)
        H += (self.beta * g2 / s ** 2) * torch.kron(self.L, torch.eye(P, dtype=DT))
        for a in self.anchors:
            if a.kind == "wall":
                H += a.weight / s ** 2 * torch.eye(self.d, dtype=DT)
        return H

    def step_bounds(self):
        """(hub curvature, joint curvature): gd on everything is stable for
        lr < 2 / joint curvature."""
        code = float(torch.linalg.eigvalsh(self.code_hessian()).max())
        return code, self.gamma ** 2 + self.lam ** 2 + code


def memory(X, edges, *, omega=OMEGA, cap=CAP, zeta=ZETA, lam=LAM, tau=TAU, s=S):
    """The distributed hub storing the rows of X on the spring graph `edges`."""
    n = X.shape[1]
    return HubMemory(X.to(DT), tuple(edges),
                     (engine.capped(omega / n / s, cap * s), engine.wall(zeta / n)),
                     gamma=1.0, lam=lam, s=s, beta=tau)


def heat(mem, cues):
    """The heat-flow protocol: the hubs with the pixels pinned, then everything."""
    with torch.no_grad():
        x = cues.clone()
        h = torch.zeros(len(x), mem.d, dtype=DT)
        x, h = engine.phase(mem, x, h, free_x=False, optimizer="gd", lr=LR, steps=STEPS)
        x, h = engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=LR, steps=STEPS)
    return x, h


# ------------------------------------------------------------------- the library build

def build(mem):
    """The memory as a CellularSheaf: pixels 0..n-1, hubs n..2n-1, then each hub's cap
    and wall anchors (stubborn, at 0). Edges: pixel-hub, springs, anchors. Returns
    (sheaf, cost, anchor stalks)."""
    n, P, s, g, lam = mem.n, mem.P, mem.s, mem.gamma, mem.lam
    data = [(v, n + v) for v in range(n)]
    springs = [(n + a, n + b) for a, b in mem.springs]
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
        F = RestrictionMap(1, 2, (2,), activation="linear")
        G = RestrictionMap(P, 2, (), activation="linear")
        with torch.no_grad():
            F.layers[0].weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=DT))
            F.layers[0].bias.zero_()
            F.layers[1].weight.copy_(torch.tensor([[g, -g], [lam, lam]], dtype=DT))
            F.layers[1].bias.zero_()
            G.layers[0].weight.zero_()
            G.layers[0].weight[0] = g * mem.A[:, v] / s
            G.layers[0].bias.copy_(torch.tensor([0.0, lam], dtype=DT))
        sheaf.source_maps[v] = F.requires_grad_(False)
        sheaf.target_maps[v] = G.requires_grad_(False)
    k = mem.beta ** 0.5 * g / s
    for e in range(n, n + len(springs)):
        sheaf.source_maps[e] = RestrictionMap(P, P, identity=True, scale=k)
        sheaf.target_maps[e] = RestrictionMap(P, P, identity=True, scale=k)
    for i, m in enumerate(maps):
        e = n + len(springs) + i
        sheaf.source_maps[e] = m
        sheaf.target_maps[e] = RestrictionMap(P, P, identity=True)
    return sheaf, cost


def library_retrieve(mem, cues, *, steps=STEPS):
    """The heat-flow protocol through sheaf.infer. Returns (x, h) at the end."""
    sheaf, cost = build(mem)
    n, P, B = mem.n, mem.P, cues.shape[0]
    xs = ([cues[:, v:v + 1].to(DT).clone() for v in range(n)]
          + [torch.zeros(B, P, dtype=DT) for _ in range(n)]
          + [torch.zeros(B, P, dtype=DT) for _ in range(sheaf.graph.n_vertices - 2 * n)])
    flow = dict(optimizer="gd", lr=LR, steps=steps)
    xs = infer(sheaf, xs, free=list(range(n, 2 * n)), cost=cost, **flow).x
    xs = infer(sheaf, xs, free=list(range(2 * n)), cost=cost, **flow).x
    return torch.cat(list(xs[:n]), dim=-1), torch.cat(xs[n:2 * n], dim=-1)


# ------------------------------------------------------------------------- held out

def key(job):
    return f"heldout|{job['arm']}|d{job['draw']}"


def run_draw(job):
    """One held-out draw (1000 cues, 1-10 flips) under heat flow on arm `job["arm"]`.

    Per level: recall; committed (the consensus code has exactly one |z_k| > c and the
    read-out is the source); mean |x_i| at the end. Also the largest deviation of a hub
    from the consensus, and lr as a fraction of the gd stability edge."""
    import time
    from . import protocol
    torch.set_num_threads(1)
    t0 = time.time()
    X = patterns.digits()
    edges = arm_edges(job["arm"], job["draw"])
    mem = memory(X, edges)
    edge_frac = LR * mem.step_bounds()[1] / 2
    cues, src, lev = protocol.heldout_draw(X, job["draw"])
    x, h = heat(mem, cues)
    bits = engine.read(x)
    z = mem.consensus(h) / mem.s
    hit = protocol.hits(X, bits, src)
    com = ((z.abs() > CAP).sum(1) == 1) & hit
    P = X.shape[0]
    spread = float((h.reshape(len(x), N, P) / mem.s - z[:, None]).abs().max())
    levels = {str(m): dict(recall=float(hit[lev == m].double().mean()),
                           committed=float(com[lev == m].double().mean()),
                           absx=float(x[lev == m].abs().mean())) for m in protocol.LEVELS}
    return dict(job, key=key(job), levels=levels, spread=spread, edge_frac=edge_frac,
                graph=graph_stats(edges), finite=bool(torch.isfinite(x).all()),
                seconds=time.time() - t0)
