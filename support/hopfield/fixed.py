"""The fixed-stalk sheaf (Appendix E.5): a central unit whose hub stalk is R^N, not R^P.

Graph K_{N,1} plus one stubborn anchor: N scalar pixels x_i, a hub holding y in R^N (a copy
of the image), and an anchor vertex pinned at 0. Per-pattern units read the hub,

    u_k = <xi^k, y> / N,   a_k = g(u_k),   c = G^-1 a,   G_kj = g(<xi^k, xi^j> / N),

with g CPWA, g = 0 up to theta and g(1) = 1, so c(xi^k) = b_k exactly. The unit g is
`ramp` relu(u - theta) / (1 - theta) or `convex2` [relu(u - theta) + 2 relu(u - theta')] /
(2 (1 - theta)), theta' = (1 + theta) / 2: two hidden ReLU units per pattern. Edge i has stalk
R^3: the pixel side (x_i, lam |x_i|, sqrt(rho) x_i), the hub side (f_i(y), lam, sqrt(rho) y_i)
with the store f(y) = Xi^T c(y). The anchor edge (scalar, L1) charges
omega sum_k min(|c_k|, cap) + zeta1 sum_k relu(-c_k). Two further anchors appear only among
the selection's candidates: a box wall box/2 sum relu(|y_i| - 1)^2 and a negated
count-sketched term -kappa N (1 - theta)/2 sum_slot (sum_k sig_k g_sat(u_k))^2.

`DenseHub.energy` / `grads` are the energy and its gradient on a batch of states (x, y);
`DenseHub.build` is the same memory as a CellularSheaf (without those two anchors), and
tests/test_fixed_color_engines.py checks the two agree. Libraries, cues and draws are the
capacity experiments', so every run pairs by draw with the central unit.
"""

from __future__ import annotations

import time

import torch

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap, infer

from . import capacity, engine, patterns

DT = torch.float64
N, K = capacity.N, capacity.K
PS, RANK, HELDOUT = capacity.PS, capacity.SELECT, capacity.HELDOUT
SCREEN = tuple(range(59100, 59130))
LR, STEPS = engine.LR, engine.STEPS
CONT = 9 * STEPS                   # phase 2 run ten times as long
HUB_SEED, HUB_JITTER = 500000, 1e-6
VER = 1
OFF = 8.0                          # relu(t + OFF) - OFF = t for every t > -OFF
P_SELECT, TOP, CHANGED_MAX = 128, 3, 5

# A cell holds the model's constants and six that never vary (layout, values, beta, eps, s,
# gamma); those stay because every record key carries them.
DENSE_DEFAULTS = dict(lam=0.05, layout="pixel", g="ramp", values="exact", omega=0.0, cap=0.0,
                      zeta1=0.0, box=0.0, beta=1.0, kappa=0.0, eps=0.0, s=1.0, gamma=1.0)
MODEL_FIELDS = ("theta", "rho", "lam", "g", "omega", "cap", "zeta1", "box", "kappa")
JOB_FIELDS = ("ver", "design", "P", "k", "draw", "proto", "lr_mult", "cont", "anneal")

# the constants selected at P = 128 and used at every P
SINGLE = dict(DENSE_DEFAULTS, lam=0.1, g="convex2", omega=1.5, cap=0.4, zeta1=1.5,
              theta=0.45, rho=0.5)


def hub_start(nB, draw):
    """The hub's start, 1e-6 N(0, I)."""
    g = torch.Generator().manual_seed(HUB_SEED + draw)
    return HUB_JITTER * torch.randn(nB, N, generator=g, dtype=DT)


# ------------------------------------------------------------------------ the memory

class DenseHub:
    """One fixed-stalk memory. X (P, N) in {-1, +1}."""

    def __init__(self, X, *, theta, rho, lam=0.05, g="ramp", omega=0.0, cap=0.0, zeta1=0.0,
                 box=0.0, kappa=0.0):
        if g not in ("ramp", "convex2"):
            raise ValueError(g)
        self.X = X.to(DT)
        self.P, self.N = self.X.shape
        self.theta, self.rho, self.lam = float(theta), float(rho), float(lam)
        self.gform = g
        self.omega, self.cap, self.zeta1 = float(omega), float(cap), float(zeta1)
        self.box, self.kappa = float(box), float(kappa)
        self.Gm = self.g(self.X @ self.X.T / self.N)
        self.Ginv = torch.linalg.inv(self.Gm)
        self.condG = float(torch.linalg.cond(self.Gm))
        self.R = self.Ginv.T @ self.X                                # f = a R
        if self.kappa:
            gen = torch.Generator().manual_seed(0)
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

    def energy(self, x, y):
        xs = torch.relu(x) - torch.relu(-x)
        u, a, c = self.code(y)
        f = a @ self.R
        wells = 0.5 * self.lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
        glue = 0.5 * self.rho * ((xs - y) ** 2).sum(-1)
        e = 0.5 * ((xs - f) ** 2).sum(-1) + wells + glue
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

    def grads(self, x, y, need_x=True):
        """(dE/dx or None, dE/dy), explicit."""
        xs = torch.relu(x) - torch.relu(-x)
        mx = (x != 0).to(DT)
        u, a, c = self.code(y)
        f = a @ self.R
        dgu = self.dg(u)
        gy = torch.zeros_like(y)
        r = xs - f                                  # data residual, pixel side minus hub
        gx = r * mx + self.rho * (xs - y) * mx if need_x else None
        dL_da = -(r @ self.R.T)                     # through f = a R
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
        return gx, gy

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
        """The memory as a CellularSheaf: pixels 0..N-1, the hub N and the stubborn anchor
        N + 1 on edge N (L1). Returns (sheaf, cost). Covers box = kappa = 0."""
        if self.box or self.kappa:
            raise ValueError("the library build covers box = kappa = 0")
        N, P, th = self.N, self.P, self.theta
        graph = Graph(N + 2, [(i, N) for i in range(N)] + [(N, N + 1)], stubborn=[N + 1])
        sheaf = CellularSheaf(graph, [1] * N + [N, 1], [3] * N + [1])

        # the units whose combination is g(u): rows xi / N and biases; a = units @ Am^T
        Kx = self.X / N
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
        U = Wu.shape[0]
        for i in range(N):                       # pixel side: (x, lam |x|, sqrt(rho) x)
            F = RestrictionMap(1, 3, (2,), activation="linear")
            rows = [[1.0, -1.0], [self.lam, self.lam], [self.rho ** 0.5, -self.rho ** 0.5]]
            with torch.no_grad():
                F.layers[0].weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=DT))
                F.layers[0].bias.zero_()
                F.layers[1].weight.copy_(torch.tensor(rows, dtype=DT))
                F.layers[1].bias.zero_()
            sheaf.source_maps[i] = F.requires_grad_(False)
        for i in range(N):                       # hub side: (f_i(y), lam, sqrt(rho) y_i)
            G = RestrictionMap(N, 3, (U + 1,), activation="linear")
            W1 = torch.cat([Wu, torch.zeros(1, N, dtype=DT)])
            W1[U, i] = 1.0
            b1 = torch.cat([bu, torch.tensor([OFF], dtype=DT)])
            out = torch.zeros(3, U + 1, dtype=DT)
            out[0, :U] = self.R[:, i] @ Am
            out[2, U] = self.rho ** 0.5
            bias = torch.tensor([0.0, self.lam, -self.rho ** 0.5 * OFF], dtype=DT)
            with torch.no_grad():
                G.layers[0].weight.copy_(W1)
                G.layers[0].bias.copy_(b1)
                G.layers[1].weight.copy_(out)
                G.layers[1].bias.copy_(bias)
            sheaf.target_maps[i] = G.requires_grad_(False)
        # the anchor: omega sum min(|c|, cap) + zeta1 sum relu(-c), with c = Gc @ units
        M = RestrictionMap(N, 1, (U, 4 * P), activation="linear")
        Gc = self.Ginv @ Am
        zero, cap = torch.zeros(P, dtype=DT), torch.full((P,), -self.cap, dtype=DT)
        ones = torch.ones(P, dtype=DT)
        out = torch.cat([self.omega * ones, -self.omega * ones,
                         (self.omega + self.zeta1) * ones, -self.omega * ones])[None]
        layers = [(Wu, bu), (torch.cat([Gc, Gc, -Gc, -Gc]), torch.cat([zero, cap, zero, cap])),
                  (out, torch.zeros(1, dtype=DT))]
        with torch.no_grad():
            for layer, (W, b) in zip(M.layers, layers):
                layer.weight.copy_(W)
                layer.bias.copy_(b)
        sheaf.source_maps[N] = M.requires_grad_(False)
        sheaf.target_maps[N] = RestrictionMap(1, 1, identity=True)
        return sheaf, {N: L1Potential()}

    def library_state(self, x, y):
        nB = x.shape[0]
        return ([x[:, i:i + 1].clone() for i in range(self.N)]
                + [y.clone(), torch.zeros(nB, 1, dtype=DT)])

    def library_retrieve(self, q, y0, steps=STEPS):
        """`retrieve` through sheaf.infer: the hub free, then everything but the anchor."""
        sheaf, cost = self.build()
        xs = self.library_state(q.to(DT), y0)
        xs = infer(sheaf, xs, free=[self.N], cost=cost, optimizer="gd", lr=LR, steps=steps).x
        xs = infer(sheaf, xs, cost=cost, optimizer="gd", lr=LR, steps=steps).x
        return torch.cat(list(xs[:self.N]), dim=-1), xs[self.N]

    def library_energy(self, x, y):
        sheaf, cost = self.build()
        return sheaf.energy(self.library_state(x, y), cost=cost)


def make(X, cell):
    """A DenseHub from a cell dict."""
    return DenseHub(X, **{k: cell[k] for k in MODEL_FIELDS})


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
    """A cell: DENSE_DEFAULTS updated by kw."""
    return dict(DENSE_DEFAULTS, **kw)


def job(cell, P, draw, *, cont=False):
    """`cell` at P on library `draw`; with `cont`, phase 2 also runs ten times as long. The
    other fields are constant and part of every record and key."""
    j = dict(ver=VER, design="dense", cell=dict(cell), P=int(P), k=K, draw=int(draw),
             proto="heat", lr_mult=1.0, cont=bool(cont), anneal=[])
    j["key"] = key(j)
    return j


# ------------------------------------------------------------------------- the run

def retrieve(mem, q, y0, *, steps=STEPS):
    """Phase 1 (pixels pinned at the cues q) then phase 2 (pixels and hub), gd at LR from the
    hub start y0. Returns (x, y, y at the end of phase 1)."""
    with torch.no_grad():
        x, y1 = engine.phase(mem, q, y0, free_x=False, lr=LR, steps=steps)
        x, y = engine.phase(mem, x, y1, free_x=True, lr=LR, steps=steps)
    return x, y, y1


def outcomes(X, q, src, x):
    """Per-cue flags for final pixels x."""
    bits = engine.read(x)
    hit = (bits == X[src]).all(1)
    match = (bits @ X.T).round() == X.shape[1]                 # read-out is a stored pattern
    stored = match.any(1)
    near = (x - bits).abs().max(1).values <= 0.05
    return dict(bits=bits, hit=hit, ends=(stored & near), ends_src=(hit & near),
                is_cue=(bits == q).all(1), stored=stored)


def lrL(mem, x, y, free_x):
    """LR times the largest Hessian eigenvalue of the energy over the free block: 25 power
    iterations with autograd Hessian-vector products, at the first six states."""
    x, y = x[:6].detach(), y[:6].detach()

    def hvp(vx, vy):
        with torch.enable_grad():
            xv = x.clone().requires_grad_(free_x)
            yv = y.clone().requires_grad_(True)
            E = mem.energy(xv, yv).sum()
            if free_x:
                gx, gy = torch.autograd.grad(E, (xv, yv), create_graph=True)
                dot = (gx * vx).sum() + (gy * vy).sum()
                hx, hy = torch.autograd.grad(dot, (xv, yv))
                return hx, hy
            (gy,) = torch.autograd.grad(E, (yv,), create_graph=True)
            (hy,) = torch.autograd.grad((gy * vy).sum(), (yv,))
            return torch.zeros_like(x), hy

    g = torch.Generator().manual_seed(7)
    vx = torch.randn(x.shape, generator=g, dtype=DT) if free_x else torch.zeros_like(x)
    vy = torch.randn(y.shape, generator=g, dtype=DT)
    lam = 0.0
    for _ in range(25):
        nrm = (vx.pow(2).sum() + vy.pow(2).sum()).sqrt()
        vx, vy = vx / nrm, vy / nrm
        hx, hy = hvp(vx, vy)
        lam = float((hx * vx).sum() + (hy * vy).sum())
        vx, vy = hx, hy
    return LR * abs(lam)


def run_one(j):
    """One (cell, P, draw): 100 cues through `retrieve`; with `cont`, phase 2 continued to ten
    times its length, and the share of read-outs that change."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t0 = time.time()
    X = capacity.library(j["P"], j["draw"])
    q, src = capacity.cues(X, j["draw"])
    rec = {f: j[f] for f in JOB_FIELDS}
    rec.update(cell=j["cell"], key=j["key"])
    mem = make(X, j["cell"])
    rec.update(condG=mem.condG, residual=mem.residual(), hidden=mem.hidden_units())
    y0 = hub_start(len(q), j["draw"])
    rec["lrL_start"] = lrL(mem, q, y0 + 1e-3, free_x=False)
    x, y, y1 = retrieve(mem, q, y0)
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    rec["finite"] = finite
    if not finite:
        rec.update(recall=0.0, seconds=time.time() - t0)
        return rec
    rec["lrL_end"] = lrL(mem, x, y, free_x=True)
    o = outcomes(X, q, src, x)
    ref = patterns.references(X, q, src, K)
    rec.update(recall=float(o["hit"].double().mean()), ends=float(o["ends"].double().mean()),
               ends_src=float(o["ends_src"].double().mean()),
               is_cue=float(o["is_cue"].double().mean()),
               stored=float(o["stored"].double().mean()),
               nn=float(ref["nn"].mean()), map=float(ref["map"].mean()),
               absx=float(x.abs().mean()))
    _, a, c = mem.code(y)
    _, a1, _ = mem.code(y1)
    rec.update(blend=float(((a > 0.1).sum(1) >= 2).double().mean()),
               off=float((a <= 0).all(1).double().mean()),
               p1_top=float((a1.argmax(1) == src).double().mean()),
               p1_off=float((a1 <= 0).all(1).double().mean()))
    if j["cont"]:
        x2, _ = engine.continue_flow(mem, x, y, lr=LR, steps=CONT)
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

def ranked(cells, have, draws):
    """[(mean recall over `draws` at P = 128, cell)], best first; ties: the smaller omega,
    then the smaller theta. Every record must be in `have`."""
    rows = []
    for cell in cells:
        recs = [have[job(cell, P_SELECT, d)["key"]] for d in draws]
        rows.append((sum(r["recall"] for r in recs) / len(recs), cell))
    rows.sort(key=lambda t: (-round(t[0], 12), t[1]["omega"], t[1]["theta"]))
    return rows


def valid(have, cell):
    """The validity rule on the rank draws: every run finite, lr L_end < 2, at most 5 of 100
    read-outs changed on the worst draw under the continuation, recall above 0."""
    recs = [have[job(cell, P_SELECT, d, cont=True)["key"]] for d in RANK]
    return all(r["finite"] and r["finite_cont"] and r["lrL_end"] < 2
               and r["changed_n"] <= CHANGED_MAX and r["recall"] > 0 for r in recs)


def _missing(jobs, have):
    return [j for j in jobs if j["key"] not in have]


def select(cands, have):
    """The selection at P = 128: rank the candidates on the 5 rank draws, keep the 3 best
    valid cells (validity checked best first), rank those on the 30 screen draws.

    Returns (rank rows, the cells screened, screen rows, the pick, the jobs still needed);
    the pick is None while jobs are needed."""
    need = _missing([job(c, P_SELECT, d) for c in cands for d in RANK], have)
    if need:
        return [], [], [], None, need
    rows = ranked(cands, have, RANK)
    screened = []
    for _, cell in rows:
        need = _missing([job(cell, P_SELECT, d, cont=True) for d in RANK], have)
        if need:
            return rows, screened, [], None, need
        if valid(have, cell):
            screened.append(cell)
            if len(screened) == TOP:
                break
    need = _missing([job(c, P_SELECT, d) for c in screened for d in SCREEN], have)
    if need:
        return rows, screened, [], None, need
    srows = ranked(screened, have, SCREEN)
    return rows, screened, srows, srows[0][1] if srows else None, []


def storage_stats(X):
    """Smallest singular value and condition number of G for library X at SINGLE."""
    mem = make(X, SINGLE)
    sv = torch.linalg.svdvals(mem.Gm)
    return float(sv.min()), float(sv.max() / sv.min())
