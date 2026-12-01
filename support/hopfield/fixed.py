"""The fixed-stalk sheaf (Appendix E.5): a central unit whose hub stalk is R^N, not R^P.

Graph K_{N,1} plus one stubborn anchor: N scalar pixels x_i, a hub holding y in R^N (a copy
of the image), and an anchor vertex pinned at 0. Per-pattern units read the hub,

    u_k = <xi^k, y> / N,   a_k = g(u_k),   c = G^-1 a,   G_kj = g(<xi^k, xi^j> / N),

with g CPWA, g = 0 up to theta and g(1) = 1, so c(xi^k) = b_k exactly. The unit g is
`ramp` relu(u - theta) / (1 - theta) or `convex2` [relu(u - theta) + 2 relu(u - theta')] /
(2 (1 - theta)), theta' = (1 + theta) / 2: two hidden ReLU units per pattern. Edge i has stalk
R^3: the pixel side (gamma x_i, lam |x_i|, sqrt(rho) x_i), the hub side
(gamma f_i(y), lam, sqrt(rho) y_i) with the store f(y) = Xi^T c(y). The anchor edge (scalar,
L1) charges omega sum_k min(|c_k|, cap) + zeta1 sum_k relu(-c_k). Two further anchors appear
only among the selection's candidates: a box wall box/2 sum relu(|y_i| - 1)^2 and a negated
count-sketched term -kappa N (1 - theta)/2 sum_slot (sum_k sig_k g_sat(u_k))^2.

The engine (`DenseHub.energy` / `grads`) is the flow with its gradient written out, on the
batched state (x, h = s y); `DenseHub.build` is the same memory as a CellularSheaf, and
tests/test_fixed_color_engines.py checks the two agree. Retrieval is the digits' heat-flow
protocol: the hub from s 1e-6 N(0, I) (seed 500000 + draw), phase 1 with the pixels pinned,
phase 2 with every vertex free but the anchor, gd at lr 0.02, 2000 + 2000 steps; read-out
sgn x with sgn 0 = +1.

Libraries and cues are the capacity experiments' (`random_library(P, 25, seed=draw)`, 5 flips,
`flip_cues` with seed 100000 + draw), so every run pairs by draw with the central unit.
"""

from __future__ import annotations

import time

import torch

from . import engine, patterns
from .capacity import random_library

DT = torch.float64
N, K, B = 25, 5, 100
LIB_SEED, CUE_SEED, HUB_SEED = 0, 100000, 500000
RANK = tuple(range(59000, 59005))
SCREEN = tuple(range(59100, 59130))
HELDOUT = tuple(range(59200, 59230))
LR, STEPS, CONT = 0.02, 2000, 18000
HUB_JITTER = 1e-6
VER = 1
PS = (16, 32, 64, 128, 256, 512, 1024)
OFF = 8.0                          # relu(t + OFF) - OFF = t for every t > -OFF

DENSE_FIELDS = ("theta", "rho", "lam", "layout", "g", "values", "omega", "cap", "zeta1",
                "box", "beta", "kappa", "eps", "s", "gamma")
DENSE_DEFAULTS = dict(lam=0.05, layout="pixel", g="ramp", values="exact", omega=0.0, cap=0.0,
                      zeta1=0.0, box=0.0, beta=1.0, kappa=0.0, eps=0.0, s=1.0, gamma=1.0)
JOB_FIELDS = ("ver", "design", "P", "k", "draw", "proto", "lr_mult", "cont", "anneal")

# the constants selected at P = 128 and used at every P
SINGLE = dict(DENSE_DEFAULTS, lam=0.1, g="convex2", omega=1.5, cap=0.4, zeta1=1.5,
              theta=0.45, rho=0.5)


# ---------------------------------------------------------------- libraries and cues

def library(P, draw):
    return random_library(P, N, seed=LIB_SEED + draw)


def cues(X, k, draw):
    return patterns.flip_cues(X, k, B, seed=CUE_SEED + draw)


def hub_start(nB, d, s, draw):
    g = torch.Generator().manual_seed(HUB_SEED + draw)
    return s * HUB_JITTER * torch.randn(nB, d, generator=g, dtype=torch.float64)


# ------------------------------------------------------------------------ the memory

class DenseHub:
    """One fixed-stalk memory. X (P, N) in {-1, +1}."""

    def __init__(self, X, *, theta, rho, lam=0.05, layout="pixel", g="ramp", values="exact",
                 omega=0.0, cap=0.0, zeta1=0.0, box=0.0, beta=1.0, kappa=0.0, eps=0.0,
                 s=1.0, gamma=1.0, sketch_seed=0):
        if layout != "pixel" or values != "exact" or eps:
            raise ValueError("this engine covers the pixel layout, exact values and eps = 0")
        if g not in ("ramp", "convex2"):
            raise ValueError(g)
        if not 0.0 <= theta < 1.0:
            raise ValueError("theta must lie in [0, 1)")
        self.X = X.to(DT)
        self.P, self.N = self.X.shape
        self.n, self.d = self.N, self.N
        self.theta, self.rho, self.lam = float(theta), float(rho), float(lam)
        self.gform = g
        self.omega, self.cap, self.zeta1 = float(omega), float(cap), float(zeta1)
        self.box, self.kappa = float(box), float(kappa)
        self.s, self.gamma = float(s), float(gamma)
        Gm = self.g(self.X @ self.X.T / self.N)
        self.Gm = Gm
        self.Ginv = torch.linalg.inv(Gm)
        self.condG = float(torch.linalg.cond(Gm))
        self.R = self.Ginv.T @ self.X                                # f = a R
        if self.kappa:
            gen = torch.Generator().manual_seed(sketch_seed)
            self.sig = torch.where(torch.rand(self.P, generator=gen, dtype=DT) < 0.5, -1.0, 1.0).to(DT)
            self.slot = torch.arange(self.P) % self.N

    # ------------------------------------------------------------------ the units

    def g(self, u):
        th = self.theta
        if self.gform == "ramp":
            return torch.relu(u - th) / (1 - th)
        tm = (1 + th) / 2
        return (torch.relu(u - th) + 2 * torch.relu(u - tm)) / (2 * (1 - th))

    def dg(self, u):
        """g' with the library's ReLU convention (relu'(0) = 0, strict inequalities)."""
        th = self.theta
        if self.gform == "ramp":
            return (u > th).to(DT) / (1 - th)
        tm = (1 + th) / 2
        return ((u > th).to(DT) + 2 * (u > tm).to(DT)) / (2 * (1 - th))

    def gsat(self, u):
        th = self.theta
        return (torch.relu(u - th) - torch.relu(u - 1)) / (1 - th)

    def dgsat(self, u):
        th = self.theta
        return ((u > th).to(DT) - (u > 1).to(DT)) / (1 - th)

    def code(self, y):
        """(u, a, c) for hub values y (B, N)."""
        u = y @ self.X.T / self.N
        a = self.g(u)
        c = a @ self.Ginv.T
        return u, a, c

    # ------------------------------------------------------------- energy and gradient

    def energy(self, x, h):
        y = h / self.s
        xs = torch.relu(x) - torch.relu(-x)
        u, a, c = self.code(y)
        f = a @ self.R
        wells = 0.5 * self.lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
        glue = 0.5 * self.rho * ((xs - y) ** 2).sum(-1)
        e = 0.5 * self.gamma ** 2 * ((xs - f) ** 2).sum(-1) + wells + glue
        if self.omega or self.zeta1:
            e = e + self.omega * torch.clamp(c.abs(), max=self.cap).sum(-1) \
                  + self.zeta1 * torch.relu(-c).sum(-1)
        if self.box:
            e = e + 0.5 * self.box * (torch.relu(y.abs() - 1) ** 2).sum(-1)
        if self.kappa:
            S = self._slots(self.sig * self.gsat(u))
            e = e - 0.5 * self.kappa * self.N * (1 - self.theta) * (S ** 2).sum(-1)
        return e

    def _slots(self, v):
        """sum over k in each slot (B, N)."""
        out = torch.zeros(v.shape[0], self.N, dtype=DT)
        return out.index_add_(1, self.slot, v)

    def grads(self, x, h, need_x=True):
        """(dE/dx or None, dE/dh), explicit."""
        y = h / self.s
        xs = torch.relu(x) - torch.relu(-x)
        mx = (x != 0).to(DT)
        u, a, c = self.code(y)
        f = a @ self.R
        dgu = self.dg(u)
        gy = torch.zeros_like(y)
        r = xs - f                                  # data residual, pixel side minus hub
        gx = self.gamma ** 2 * r * mx + self.rho * (xs - y) * mx if need_x else None
        dL_da = -self.gamma ** 2 * (r @ self.R.T)   # through f = a R
        gy = gy - self.rho * (xs - y)
        if self.omega or self.zeta1:
            w = self.omega
            dL_dc = (w * ((c > 0).to(DT) - (c > self.cap).to(DT) - (c < 0).to(DT)
                          + (c < -self.cap).to(DT)) - self.zeta1 * (c < 0).to(DT))
            dL_da = dL_da + dL_dc @ self.Ginv            # c = a Ginv^T
        dL_du = dL_da * dgu
        if self.kappa:
            S = self._slots(self.sig * self.gsat(u))
            dL_du = dL_du - self.kappa * self.N * (1 - self.theta) * \
                S[:, self.slot] * self.sig * self.dgsat(u)
        gy = gy + dL_du @ self.X / self.N
        if self.box:
            gy = gy + self.box * torch.relu(y.abs() - 1) * torch.sign(y)
        if need_x:
            gx = gx + self.lam ** 2 * (x.abs() - 1) * torch.sign(x)
        return gx, gy / self.s

    # -------------------------------------------------------------------- diagnostics

    def residual(self):
        """max |f(xi^k) - xi^k| over the library."""
        _, a, _ = self.code(self.X)
        return float((a @ self.R - self.X).abs().max())

    def hidden_units(self):
        """Hidden ReLU units carrying the store in one hub-side map: P for the ramp, 2P for
        the convex unit (the map also has one pass-through unit for the glue)."""
        return self.P * (1 if self.gform == "ramp" else 2)

    # ---------------------------------------------------------------- the library build

    def build(self):
        """The memory as a CellularSheaf: pixels 0..N-1, the hub N, stubborn anchors after it.
        Returns (sheaf, cost, anchor stalks). Covers kappa = 0."""
        from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap
        if self.kappa:
            raise ValueError("the library build covers kappa = 0")
        N, P, s, th = self.N, self.P, self.s, self.theta
        hub = N
        edges = [(i, hub) for i in range(N)]
        edge_dims = [3] * N
        stalks, cost, extra = [], {}, []

        def add_anchor(dim, kind):
            edges.append((hub, N + 1 + len(stalks)))
            edge_dims.append(dim)
            stalks.append(dim)
            extra.append(kind)
            return len(edges) - 1

        if self.omega or self.zeta1:
            cost[add_anchor(1, "capcode")] = L1Potential()
        if self.box:
            add_anchor(N, "box")
        nv = N + 1 + len(stalks)
        graph = Graph(nv, edges, stubborn=range(N + 1, nv))
        sheaf = CellularSheaf(graph, [1] * N + [N] + stalks, edge_dims)

        # the units whose combination is g(u): rows xi / (s N), biases, and a = A units
        Kx = self.X / (s * N)
        if self.gform == "ramp":
            Wl, bl = [Kx], [torch.full((P,), -th, dtype=DT)]
            coef = [torch.full((P,), 1 / (1 - th), dtype=DT)]
        else:
            tm = (1 + th) / 2
            Wl, bl = [Kx, Kx], [torch.full((P,), -th, dtype=DT), torch.full((P,), -tm, dtype=DT)]
            coef = [torch.full((P,), 1 / (2 * (1 - th)), dtype=DT),
                    torch.full((P,), 2 / (2 * (1 - th)), dtype=DT)]
        Wu, bu = torch.cat(Wl), torch.cat(bl)
        Am = torch.cat([torch.diag(cf) for cf in coef], dim=1)
        ab = torch.zeros(P, dtype=DT)
        U = Wu.shape[0]
        for i in range(N):                       # pixel side: (gamma x, lam |x|, sqrt(rho) x)
            F = RestrictionMap(1, 3, (2,), activation="linear")
            rows = [[self.gamma, -self.gamma], [self.lam, self.lam],
                    [self.rho ** 0.5, -self.rho ** 0.5]]
            with torch.no_grad():
                F.layers[0].weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=DT))
                F.layers[0].bias.zero_()
                F.layers[1].weight.copy_(torch.tensor(rows, dtype=DT))
                F.layers[1].bias.zero_()
            sheaf.source_maps[i] = F.requires_grad_(False)
        for i in range(N):                       # hub side: (gamma f_i(y), lam, sqrt(rho) y_i)
            G = RestrictionMap(N, 3, (U + 1,), activation="linear")
            W1 = torch.cat([Wu, torch.zeros(1, N, dtype=DT)])
            W1[U, i] = 1 / s
            b1 = torch.cat([bu, torch.tensor([OFF], dtype=DT)])
            out = torch.zeros(3, U + 1, dtype=DT)
            out[0, :U] = self.gamma * (self.R[:, i] @ Am)
            out[2, U] = self.rho ** 0.5
            bias = torch.tensor([self.gamma * float(self.R[:, i] @ ab), self.lam,
                                 -self.rho ** 0.5 * OFF], dtype=DT)
            with torch.no_grad():
                G.layers[0].weight.copy_(W1)
                G.layers[0].bias.copy_(b1)
                G.layers[1].weight.copy_(out)
                G.layers[1].bias.copy_(bias)
            sheaf.target_maps[i] = G.requires_grad_(False)
        for k, kind in enumerate(extra):
            e = N + k
            dim = stalks[k]
            if kind == "capcode":                # omega sum min(|c|, cap) + zeta1 sum relu(-c)
                M = RestrictionMap(N, 1, (U, 4 * P), activation="linear")
                Gc = self.Ginv @ Am              # c = Gc @ units + Ginv @ ab
                cb = self.Ginv @ ab
                W2 = torch.cat([Gc, Gc, -Gc, -Gc])
                b2 = torch.cat([cb, cb - self.cap, -cb, -cb - self.cap])
                out = torch.cat([self.omega * torch.ones(P, dtype=DT), -self.omega * torch.ones(P, dtype=DT),
                                 (self.omega + self.zeta1) * torch.ones(P, dtype=DT),
                                 -self.omega * torch.ones(P, dtype=DT)])[None]
                layers = [(Wu, bu), (W2, b2), (out, torch.zeros(1, dtype=DT))]
            else:                                # box: sqrt(box) relu(|y| - 1)
                M = RestrictionMap(N, N, (2 * N,), activation="linear")
                I = torch.eye(N, dtype=DT) / s
                W1 = torch.cat([I, -I])
                b1 = -torch.ones(2 * N, dtype=DT)
                out = torch.cat([torch.eye(N, dtype=DT), torch.eye(N, dtype=DT)], dim=1) * self.box ** 0.5
                layers = [(W1, b1), (out, torch.zeros(N, dtype=DT))]
            with torch.no_grad():
                for layer, (W, b) in zip(M.layers, layers):
                    layer.weight.copy_(W)
                    layer.bias.copy_(b)
            sheaf.source_maps[e] = M.requires_grad_(False)
            sheaf.target_maps[e] = RestrictionMap(dim, dim, identity=True)
        return sheaf, cost, tuple(stalks)

    def library_state(self, stalks, x, h):
        nB = x.shape[0]
        return ([x[:, i:i + 1].clone() for i in range(self.N)] + [h.clone()]
                + [torch.zeros(nB, k, dtype=DT) for k in stalks])

    def library_retrieve(self, q, h0, steps1, steps2, lr):
        """The heat-flow protocol through sheaf.infer: hub free, then everything free."""
        from sheaf import infer
        sheaf, cost, stalks = self.build()
        xs = self.library_state(stalks, q.to(DT), h0)
        xs = infer(sheaf, xs, free=[self.N], cost=cost, optimizer="gd", lr=lr, steps=steps1).x
        xs = infer(sheaf, xs, cost=cost, optimizer="gd", lr=lr, steps=steps2).x
        return torch.cat(list(xs[:self.N]), dim=-1), xs[self.N]

    def library_energy(self, x, h):
        sheaf, cost, stalks = self.build()
        return sheaf.energy(self.library_state(stalks, x, h), cost=cost)


def make(X, cell):
    """A DenseHub from a cell dict."""
    return DenseHub(X, **{k: cell[k] for k in DENSE_FIELDS if k in cell})


# ------------------------------------------------------------------------------ jobs

def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_fmt(x) for x in v) + "]"
    return str(v)


def key(j):
    """Resume key: every field that changes the measurement."""
    head = [f"v{j['ver']}", j["design"], f"P{j['P']}", f"k{j['k']}", f"d{j['draw']}",
            j["proto"], f"lr{_fmt(j['lr_mult'])}", f"cont{int(j['cont'])}",
            f"an{_fmt(j['anneal'])}"]
    cell = j["cell"]
    return "|".join(head + [f"{f}={_fmt(cell[f])}" for f in sorted(cell)])


def dense_cell(**kw):
    cell = dict(DENSE_DEFAULTS)
    cell.update(kw)
    for f in ("theta", "rho", "lam", "omega", "cap", "zeta1", "box", "beta", "kappa", "eps",
              "s", "gamma"):
        cell[f] = float(cell[f])
    return cell


def job(cell, P, draw, *, k=K, lr_mult=1.0, cont=False):
    j = dict(ver=VER, design="dense", cell=dict(cell), P=int(P), k=int(k), draw=int(draw),
             proto="heat", lr_mult=float(lr_mult), cont=bool(cont), anneal=[])
    j["key"] = key(j)
    return j


# ------------------------------------------------------------------------- the run

def heat(mem, x0, h0, *, lr, steps1, steps2):
    """Phase 1 (pixels pinned) then phase 2, plain gd. Returns (x, h, h at the end of
    phase 1)."""
    with torch.no_grad():
        x, h = x0.clone(), h0.clone()
        x, h = engine.phase(mem, x, h, free_x=False, optimizer="gd", lr=lr, steps=steps1)
        h1 = h.clone()
        x, h = engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=lr, steps=steps2)
    return x, h, h1


def outcomes(X, q, src, x):
    """Per-cue flags for final pixels x."""
    bits = engine.read(x)
    hit = (bits == X[src]).all(1)
    match = (bits @ X.T).round() == X.shape[1]                 # read-out is a stored pattern
    stored = match.any(1)
    near = (x - bits).abs().max(1).values <= 0.05
    return dict(bits=bits, hit=hit, ends=(stored & near), ends_src=(hit & near),
                is_cue=(bits == q).all(1), stored=stored)


def lrL(mem, x, h, lr, free_x, n=6, iters=25):
    """lr times the largest Hessian eigenvalue of the energy over the free block, by power
    iteration with autograd Hessian-vector products, at n states."""
    x, h = x[:n].detach(), h[:n].detach()

    def hvp(vx, vh):
        with torch.enable_grad():
            xv = x.clone().requires_grad_(free_x)
            hv = h.clone().requires_grad_(True)
            E = mem.energy(xv, hv).sum()
            if free_x:
                gx, gh = torch.autograd.grad(E, (xv, hv), create_graph=True)
                dot = (gx * vx).sum() + (gh * vh).sum()
                hx, hh = torch.autograd.grad(dot, (xv, hv))
                return hx, hh
            (gh,) = torch.autograd.grad(E, (hv,), create_graph=True)
            (hh,) = torch.autograd.grad((gh * vh).sum(), (hv,))
            return torch.zeros_like(x), hh

    g = torch.Generator().manual_seed(7)
    vx = torch.randn(x.shape, generator=g, dtype=torch.float64) if free_x else torch.zeros_like(x)
    vh = torch.randn(h.shape, generator=g, dtype=torch.float64)
    lam = 0.0
    for _ in range(iters):
        nrm = (vx.pow(2).sum() + vh.pow(2).sum()).sqrt()
        vx, vh = vx / nrm, vh / nrm
        hx, hh = hvp(vx, vh)
        lam = float((hx * vx).sum() + (hh * vh).sum())
        vx, vh = hx, hh
    return lr * abs(lam)


def run_one(j):
    """One (cell, P, draw): 100 cues through the protocol; with `cont`, 18 000 more phase-2
    steps, and the share of read-outs that change."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    X = library(j["P"], j["draw"])
    q, src = cues(X, j["k"], j["draw"])
    rec = {f: j[f] for f in JOB_FIELDS}
    rec.update(cell=j["cell"], key=j["key"])
    mem = make(X, j["cell"])
    rec.update(condG=mem.condG, residual=mem.residual(), hidden=mem.hidden_units())
    h0 = hub_start(len(q), mem.d, mem.s, j["draw"])
    m = j["lr_mult"]
    lr, s1, s2 = LR * m, int(round(STEPS / m)), int(round(STEPS / m))
    rec["lrL_start"] = lrL(mem, q, h0 + 1e-3, lr, free_x=False)
    x, h, h1 = heat(mem, q, h0, lr=lr, steps1=s1, steps2=s2)
    rec["chunks"] = None
    finite = bool(torch.isfinite(x).all() and torch.isfinite(h).all())
    rec["finite"] = finite
    if not finite:
        rec.update(recall=0.0, seconds=time.time() - t0)
        return rec
    rec["lrL_end"] = lrL(mem, x, h, lr, free_x=True)
    o = outcomes(X, q, src, x)
    ref = patterns.references(X, q, src, j["k"])
    rec.update(recall=float(o["hit"].double().mean()), ends=float(o["ends"].double().mean()),
               ends_src=float(o["ends_src"].double().mean()),
               is_cue=float(o["is_cue"].double().mean()),
               stored=float(o["stored"].double().mean()),
               nn=float(ref["nn"].mean()), map=float(ref["map"].mean()),
               absx=float(x.abs().mean()))
    _, a, c = mem.code(h / mem.s)
    _, a1, _ = mem.code(h1 / mem.s)
    rec.update(blend=float(((a > 0.1).sum(1) >= 2).double().mean()),
               off=float((a <= 0).all(1).double().mean()),
               p1_top=float((a1.argmax(1) == src).double().mean()),
               p1_off=float((a1 <= 0).all(1).double().mean()))
    if j["cont"]:
        with torch.no_grad():
            x2, h2 = engine.continue_flow(mem, x.clone(), h.clone(), lr=lr,
                                          steps=int(round(CONT / m)))
        ok = bool(torch.isfinite(x2).all())
        o2 = outcomes(X, q, src, x2) if ok else None
        changed = (o2["bits"] != o["bits"]).any(1) if ok else torch.ones(len(q), dtype=torch.bool)
        rec.update(finite_cont=ok, changed=float(changed.double().mean()),
                   changed_n=int(changed.sum()),
                   recall_cont=float(o2["hit"].double().mean()) if ok else 0.0,
                   ends_cont=float(o2["ends"].double().mean()) if ok else 0.0)
    rec["seconds"] = time.time() - t0
    return rec


# ------------------------------------------------------------------------- selection

def ranked(cands, have, P, draws, cont):
    """[(mean recall, worst changed, cell)] over the candidates with every draw recorded,
    best first; ties: the smaller omega, then the smaller theta."""
    rows = []
    for cell in cands:
        recs = [have.get(job(cell, P, d, cont=cont)["key"]) for d in draws]
        if any(r is None for r in recs):
            continue
        mean = sum(r.get("recall", 0.0) for r in recs) / len(recs)
        worst = max(r.get("changed_n", 0) for r in recs) if cont else None
        rows.append((mean, worst, cell))
    rows.sort(key=lambda t: (-round(t[0], 12), t[2].get("omega", 0.0), t[2].get("theta", 0.0)))
    return rows


def valid(have, cell, P):
    """The validity rule on the rank draws: every run finite, lr L_end < 2, at most 5 of 100
    read-outs changed on the worst draw under the continuation, recall above 0."""
    recs = [have.get(job(cell, P, d, cont=True)["key"]) for d in RANK]
    if any(r is None for r in recs):
        return None
    return all(r["finite"] and r.get("finite_cont", False) and r["lrL_end"] < 2
               and r["changed_n"] <= 5 and r["recall"] > 0 for r in recs)


def select(cands, have, P=128, top=3):
    """The selection: rank the candidates on the 5 rank draws, keep the `top` best valid
    cells (validity checked best first), rank those on the 30 screen draws. Returns
    (rank rows, the cells screened, screen rows, the pick); None where records are missing."""
    rows = ranked(cands, have, P, RANK, cont=False)
    screened = []
    for _, _, cell in rows:
        ok = valid(have, cell, P)
        if ok is None:
            break
        if ok:
            screened.append(cell)
        if len(screened) == top:
            break
    srows = ranked(screened, have, P, SCREEN, cont=False)
    pick = srows[0][2] if len(srows) == len(screened) and srows else None
    return rows, screened, srows, pick


def storage_stats(X, cell=SINGLE):
    """Smallest singular value and condition number of G for library X."""
    mem = make(X, cell)
    sv = torch.linalg.svdvals(mem.Gm)
    return float(sv.min()), float(sv.max() / sv.min())
