"""The loop sheaf (Appendix E.5): an explicit encoder closed into a cycle.

    x --[ g(x) | y / s ]-- y --[ Xi^T y / s | a ]-- a --[ (sqrt(rho) a, lam) | (sqrt(rho) x, lam |x|) ]-- x

x holds the whole pattern, y the weights the gate puts on the stored patterns (times
s = sqrt(N)), a the store's answer; the third edge ties the answer back to x and charges
every pixel for leaving +-1. The energy is

    E = 1/2 ||g(x) - y/s||^2 + 1/2 ||Xi^T y/s - a||^2 + rho/2 ||a - x||^2 + lam^2/2 || |x| - 1 ||^2.

The gate reads the overlaps s_k = <xi^k, x> / N and keeps only the leader:

    g_k(x) = relu(s_k - max_{j != k} s_j) / (1 - o_k),   o_k = max_{j != k} <xi^j, xi^k> / N,

so g(xi^k) = b_k. Where runner-ups tie, the lowest index is the runner-up (the min-network
of the library build does the same). The gate is CPWA and is a deep ReLU RestrictionMap in
`sheaf()` (`margin_map`).

Retrieval is heat flow: start (x, y, a) = (x0, 0, 0); phase 1 gradient descent on (y, a)
with x pinned, phase 2 on everything, each STEPS steps at one step lr = mult / B for every
vertex, B = `curvature_bound()`.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from sheaf import CellularSheaf, Graph, RestrictionMap, infer

from . import engine, patterns

DT = torch.float64
STEPS, CONT = 2000, 9                       # each phase; the 10x check runs CONT x STEPS more
STEPS_LONG = 20000                          # the budget clause
SELECT = tuple(range(59000, 59005))
RANK_LEVELS = (4, 7, 10)
GRID = {"rho": (0.1, 0.3, 1.0, 3.0), "lam": (0.0, 0.05, 0.1, 0.2, 0.4),
        "mult": (0.125, 0.25, 0.5, 1.0, 1.8)}
CHANGED_MAX = 5                             # of 100, worst (draw, level)


def overlap_max(X):
    """o_k: the largest overlap of pattern k with another pattern, as a fraction of N."""
    ov = X @ X.T / X.shape[1]
    return (ov - 2 * torch.eye(len(X), dtype=DT)).max(1).values


class Loop:
    """The loop storing the rows of X with constants rho and lam."""

    def __init__(self, X, *, rho=1.0, lam=0.0, s=None):
        self.X = X
        self.M, self.n = X.shape
        self.s = math.sqrt(self.n) if s is None else s
        self.rho, self.lam = rho, lam
        self.K = X / self.n
        self.gain = 1.0 / (1.0 - overlap_max(X))

    def _scores(self, x):
        """The overlaps; the division by N comes last, so equally near patterns score
        exactly equal at a +-1 cue."""
        return (x @ self.X.T) / self.n

    @staticmethod
    def _lead(sc):
        """(the winner's lead over the runner-up, the winner, the runner-up), each (B, 1)."""
        v1, i1 = sc.max(dim=-1, keepdim=True)
        v2, i2 = sc.scatter(1, i1, float("-inf")).max(dim=-1, keepdim=True)
        return v1 - v2, i1, i2

    def g(self, x):
        sc = self._scores(x)
        lead, i1, _ = self._lead(sc)
        return torch.zeros_like(sc).scatter_(1, i1, self.gain[i1] * lead)

    def _encoder(self, x, target):
        """(r, J_g(x)^T r) for the encoder edge's residual r = g(x) - target."""
        sc = self._scores(x)
        lead, i1, i2 = self._lead(sc)
        w, slope = self.gain[i1] * lead, self.gain[i1] * (lead > 0)
        r = (-target).scatter_add(1, i1, w)
        return r, slope * r.gather(1, i1) * (self.K[i1.squeeze(1)] - self.K[i2.squeeze(1)])

    def energy(self, x, y, z):
        e = (0.5 * ((self.g(x) - y / self.s) ** 2).sum(-1)
             + 0.5 * ((y @ self.X / self.s - z) ** 2).sum(-1)
             + 0.5 * self.rho * ((z - x) ** 2).sum(-1))
        return e + 0.5 * self.lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)

    def gradient(self, x, y, z):
        """(dE/dx, dE/dy, dE/da), explicit."""
        r1, pull = self._encoder(x, y / self.s)
        r2 = y @ self.X / self.s - z
        r3 = z - x
        gx = pull - self.rho * r3 + self.lam ** 2 * (x.abs() - 1) * torch.sign(x)
        return gx, (-r1 + r2 @ self.X.T) / self.s, -r2 + self.rho * r3

    def slope_bound(self):
        """A bound on the gate's Jacobian norm (it has rank one)."""
        d = torch.cdist(self.K, self.K)
        return (self.gain.unsqueeze(1) * d).max().item()

    def curvature_bound(self):
        """A bound on the energy's Hessian wherever the gate is affine: the largest block
        row sum of norms. Gradient descent at 1 / it is stable."""
        j, s, sx = self.slope_bound(), self.s, torch.linalg.matrix_norm(self.X, 2).item()
        return max(j * j + 2 * self.rho + self.lam ** 2 + j / s,
                   j / s + (1 + sx * sx) / (s * s) + sx / s,
                   2 * self.rho + 1 + sx / s)

    def sheaf(self):
        """The loop as a CellularSheaf on the 3-cycle x -> y -> a -> x (all vertices free)."""
        n, M, s = self.n, self.M, self.s
        eye, zero, one = torch.eye(n, dtype=DT), torch.zeros(n, n, dtype=DT), torch.ones(n, dtype=DT)
        r = math.sqrt(self.rho)
        sh = CellularSheaf(Graph.cycle(3), vertex_dim=[n, M, n], edge_dim=[M, n, 2 * n])
        sh.source_maps[0] = margin_map(self.K, gain=self.gain)
        sh.target_maps[0] = fixed_map(torch.eye(M, dtype=DT) / s)
        sh.source_maps[1], sh.target_maps[1] = fixed_map(self.X.T / s), RestrictionMap(n, n, identity=True)
        sh.source_maps[2] = fixed_map(torch.cat([r * eye, zero]), torch.cat([0 * one, self.lam * one]))
        sh.target_maps[2] = _deep_map(n, [(torch.cat([eye, -eye]), torch.zeros(2 * n, dtype=DT)),
                                          (torch.cat([torch.cat([r * eye, -r * eye], 1),
                                                      torch.cat([self.lam * eye, self.lam * eye], 1)]),
                                           torch.zeros(2 * n, dtype=DT))], "linear")
        return sh


# ------------------------------------------------------------- library-map builders

def fixed_map(W, b=None, activation="linear"):
    """A frozen one-layer RestrictionMap with weight W (out, in) and bias b (default 0)."""
    out_dim, in_dim = W.shape
    m = RestrictionMap(in_dim, out_dim, activation=activation)
    with torch.no_grad():
        m.layers[0].weight.copy_(W)
        m.layers[0].bias.zero_() if b is None else m.layers[0].bias.copy_(b)
    return m.requires_grad_(False)


def _deep_map(n, layers, activation):
    """A frozen RestrictionMap whose layers are the given (weight, bias) pairs."""
    m = RestrictionMap(n, len(layers[-1][1]), hidden_dims=tuple(len(b) for _, b in layers[:-1]),
                       activation=activation)
    with torch.no_grad():
        for layer, (Wl, bl) in zip(m.layers, layers):
            layer.weight.copy_(Wl)
            layer.bias.copy_(bl)
    return m.requires_grad_(False)


def margin_map(K, gain, offset=4.0):
    """q -> gain_k relu(min_{j != k} (s_k - s_j)), s = K q: the gate as a deep ReLU map.
    Layer 0 holds every score difference shifted by `offset` (so a ReLU passes it
    unchanged); each later layer halves the list by min(a, b) = a - relu(a - b)."""
    M, n = K.shape
    pairs = [(i, j) for i in range(M) for j in range(M) if j != i]
    layers = [(torch.stack([K[i] - K[j] for i, j in pairs]),
               torch.full((len(pairs),), offset, dtype=DT))]
    eye = torch.eye(M * (M - 1), dtype=DT)
    values = [[eye[i * (M - 1) + t] for t in range(M - 1)] for i in range(M)]
    while max(len(v) for v in values) > 1:
        rows, slots = [], []
        for v in values:
            mine = []
            for a, b in zip(v[0::2], v[1::2]):
                rows += [a, a - b]                       # relu(a) = a and relu(a - b)
                mine.append((len(rows) - 2, len(rows) - 1))
            if len(v) % 2:                               # an odd one out is carried
                rows.append(v[-1])
                mine.append((len(rows) - 1, None))
            slots.append(mine)
        layers.append((torch.stack(rows), torch.zeros(len(rows), dtype=DT)))
        eye = torch.eye(len(rows), dtype=DT)
        values = [[eye[a] - (eye[b] if b is not None else 0) for a, b in mine] for mine in slots]
    rows = torch.stack([v[0] for v in values])
    layers.append((gain.unsqueeze(1) * rows, -offset * gain))
    return _deep_map(n, layers, "relu")


# -------------------------------------------------------------------------- retrieval

def heat(loop, cues, lr, steps1, steps2, cont=0):
    """Heat flow on the explicit gradient. Returns (x at the end, read-out at the end,
    read-out after `cont` more phase-2 steps or None, x after them or None)."""
    with torch.no_grad():
        x = cues.clone()
        y = torch.zeros(len(x), loop.M, dtype=x.dtype)
        z = torch.zeros_like(x)
        for _ in range(steps1):
            _, gy, gz = loop.gradient(x, y, z)
            y, z = y - lr * gy, z - lr * gz
        for _ in range(steps2):
            gx, gy, gz = loop.gradient(x, y, z)
            x, y, z = x - lr * gx, y - lr * gy, z - lr * gz
        bits = engine.read(x)
        xc, yc, zc = x, y, z
        for _ in range(cont):
            gx, gy, gz = loop.gradient(xc, yc, zc)
            xc, yc, zc = xc - lr * gx, yc - lr * gy, zc - lr * gz
        bc = engine.read(xc) if cont else None
    return x, bits, bc, (xc if cont else None)


def library_heat(loop, cues, lr, steps1, steps2):
    """The same two phases through sheaf.infer. Returns [x, y, a]."""
    sh = loop.sheaf()
    start = [cues.clone(), torch.zeros(len(cues), loop.M, dtype=cues.dtype), torch.zeros_like(cues)]
    mid = infer(sh, start, free=[1, 2], optimizer="gd", lr=lr, steps=steps1).x
    return infer(sh, mid, free=[0, 1, 2], optimizer="gd", lr=lr, steps=steps2).x


# ------------------------------------------------------------------------------- jobs

def cues_of(draws, levels):
    """Held-out style cues of several draws: (cues, src, level, draw)."""
    from . import protocol
    X = patterns.digits()
    cs, ss, ls, ds = [], [], [], []
    for d in draws:
        for m in levels:
            c, s = protocol.heldout(X, d, m)
            cs.append(c), ss.append(s)
            ls.append(torch.full((len(s),), m)), ds.append(torch.full((len(s),), d))
    return torch.cat(cs), torch.cat(ss), torch.cat(ls), torch.cat(ds)


def key(job):
    c = ",".join(f"{a}={v:g}" for a, v in job["cell"].items())
    k = f"{job['stage']}|{c}|b{job['budget']}|cont{int(job['cont'])}"
    return k + (f"|d{'-'.join(map(str, job['draws']))}" if job.get("draws") else "")


def run_job(job):
    """One cell on the selection draws (levels 4, 7, 10) or on the given held-out draws
    (levels 1-10): recall per (draw, level), and with `cont` the read-outs that change when
    phase 2 runs ten times longer."""
    import time
    torch.set_num_threads(1)
    t0 = time.time()
    X = patterns.digits()
    draws = SELECT if job["stage"] == "select" else tuple(job.get("draws", ()))
    levels = RANK_LEVELS if job["stage"] == "select" else tuple(range(1, 11))
    cues, src, lev, drw = cues_of(draws, levels)
    cell = job["cell"]
    loop = Loop(X, rho=cell["rho"], lam=cell["lam"])
    lr = cell["mult"] / loop.curvature_bound()
    steps = STEPS if job["budget"] == "short" else STEPS_LONG
    cont = job["cont"]
    x, bits, bc, xc = heat(loop, cues, lr, steps, steps, cont=CONT * steps if cont else 0)
    finite = bool(torch.isfinite(x).all() and (not cont or torch.isfinite(xc).all()))
    hit = (bits == X[src]).all(1)
    changed = (bits != bc).any(1) if cont else torch.zeros(len(src), dtype=torch.bool)
    per = {}
    for d in draws:
        for m in levels:
            sel = (drw == d) & (lev == m)
            per[f"{d}|{m}"] = dict(recall=float(hit[sel].double().mean()),
                                   changed=int(changed[sel].sum()))
    return dict(job, key=key(job), lr=lr, steps=steps, per=per, finite=finite,
                seconds=time.time() - t0)


# -------------------------------------------------------------------------- selection

def score(rec):
    return float(np.mean([v["recall"] for v in rec["per"].values()]))


def worst_changed(rec):
    return max(v["changed"] for v in rec["per"].values())


def valid(rec):
    return rec["finite"] and worst_changed(rec) <= CHANGED_MAX and score(rec) > 0


def select_job(cell, budget, cont):
    return dict(stage="select", cell=cell, budget=budget, cont=cont)


def pick(have, grid, budget):
    """(the pick's record | False if no cell is valid | None if a record is missing, the
    cells examined [(cell, score, worst changed)], the next cells to validate).

    Cells are ranked by mean selection recall on the runs without the 10x check (ties to
    the smaller values in axis order, mult last); validity is read lazily, in that order,
    from the runs with it."""
    axes = list(grid)
    recs = []
    for c in (dict(zip(axes, v)) for v in itertools.product(*grid.values())):
        r = have.get(key(select_job(c, budget, False)))
        if r is None:
            return None, [], []
        recs.append(r)
    ranked = [r for r in sorted(recs, key=lambda r: (-score(r), tuple(r["cell"][a] for a in axes)))
              if r["finite"] and score(r) > 0]
    checked = []
    for i, r in enumerate(ranked):
        v = have.get(key(select_job(r["cell"], budget, True)))
        if v is None:
            return None, checked, [x["cell"] for x in ranked[i:i + 2]]
        if valid(v):
            return v, checked, []
        checked.append((r["cell"], score(r), worst_changed(v)))
    return False, checked, []


def _beyond(vals, picked):
    """One rung beyond the picked edge (x the end ratio when both end values are positive,
    + the end difference otherwise), or None at a domain end or an interior pick."""
    vals = sorted(vals)
    if len(vals) < 2 or picked not in (vals[0], vals[-1]):
        return None
    if picked == vals[-1]:
        a, b = vals[-2], vals[-1]
        return b * b / a if a > 0 else b + (b - a)
    a, b = vals[0], vals[1]
    if a == 0:
        return None
    return a * a / b


def extended_grid(grid, pick_cell, done):
    """The grid with one rung added beyond each edge the pick sits on, once per axis
    (lam = 0 is a domain end; mult has no rung above 1.8)."""
    out = {k: list(v) for k, v in grid.items()}
    for ax, vals in grid.items():
        if ax in done:
            continue
        nxt = _beyond(vals, pick_cell[ax])
        if ax == "mult" and nxt is not None and nxt > max(vals):
            nxt = None
        if nxt is not None:
            out[ax].append(nxt)
            done.add(ax)
    return out
