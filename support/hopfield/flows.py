"""The four dynamics in each phase of retrieval, on the central-unit sheaf (Appendix E.3).

Retrieval runs two phases from (cue, z = 0): phase 1 moves the hub with the pixels pinned,
phase 2 moves pixels and hub together. Here each phase may use its own dynamics:

    gd        p <- p - lr g                                              (heat flow)
    momentum  b <- g on the first step, then b <- mu b + g; p <- p - lr b    (PyTorch SGD)
    rmsprop   v <- alpha v + (1 - alpha) g^2; p <- p - lr g / (sqrt(v) + eps) (PyTorch)
    adam      m <- b1 m + (1 - b1) g; v <- b2 v + (1 - b2) g^2;
              p <- p - lr m / (sqrt(v) + eps)                (no bias correction)

with mu = 0.9, alpha = 0.99, (b1, b2) = (0.9, 0.999), eps = 1e-8. The state of each
optimizer is reset at the start of each phase. lr is the step on every vertex in the
implementation's coordinates, where the hub holds h = s z (s = 6): see `paper_form`.

Two engines run the same flows. The batched engine (`run`) writes the updates out on
the explicit gradients of support/hopfield/engine.py, with the same in-place operations as
PyTorch; for gd, momentum and adam it reproduces the library's read-outs exactly. For
rmsprop the closed-form gradient's rounding-level differences from autograd are amplified
(3 of 30000 held-out read-outs differ), so every cell with rmsprop in either phase runs
through the library (`library_run`: sheaf.hopfield.retrieve, i.e. sheaf.infer).
"""

from __future__ import annotations

import torch

from sheaf import hopfield as H

from . import engine

DT = torch.float64
OPTS = ("gd", "momentum", "rmsprop", "adam")
NAME = dict(gd="Heat flow", momentum="Momentum", rmsprop="RMSProp", adam="Adam")
SHAPE = dict(momentum=dict(mu=0.9), rmsprop=dict(alpha=0.99, eps=1e-8),
             adam=dict(b1=0.9, b2=0.999, eps=1e-8))
# the library's names and constants for the same four dynamics
LIBOPT = dict(gd=("gd", {}), momentum=("momentum", dict(momentum=0.9)),
              rmsprop=("rmsprop", dict(alpha=0.99, eps=1e-8)),
              adam=("adam_nobc", dict(betas=(0.9, 0.999), eps=1e-8)))
STEPS = 2000


class Opt:
    """One optimizer's state over the tensors it moves, created fresh for each phase."""

    def __init__(self, name, lr):
        self.name, self.lr, self.hp, self.st = name, lr, SHAPE.get(name, {}), {}

    def step(self, key, p, g):
        lr, hp = self.lr, self.hp
        if self.name == "gd":
            return p.add_(g, alpha=-lr)
        st = self.st.setdefault(key, {})
        if self.name == "momentum":
            b = st.get("b")
            st["b"] = b = g.clone() if b is None else b.mul_(hp["mu"]).add_(g)
            return p.add_(b, alpha=-lr)
        if self.name == "rmsprop":
            v = st.setdefault("v", torch.zeros_like(p))
            v.mul_(hp["alpha"]).addcmul_(g, g, value=1 - hp["alpha"])
            return p.addcdiv_(g, v.sqrt().add_(hp["eps"]), value=-lr)
        m = st.setdefault("m", torch.zeros_like(p))
        v = st.setdefault("v", torch.zeros_like(p))
        m.lerp_(g, 1 - hp["b1"])
        v.mul_(hp["b2"]).addcmul_(g, g, value=1 - hp["b2"])
        return p.addcdiv_(m, v.sqrt().add_(hp["eps"]), value=-lr)


def phase(mem, x, h, *, free_x, name, lr, steps=STEPS):
    """`steps` of one optimizer on the batched engine; the hub always moves, the pixels
    when free_x. Returns new (x, h); the inputs are not modified."""
    opt = Opt(name, lr)
    x, h = x.clone(), h.clone()
    with torch.no_grad():
        for _ in range(steps):
            gx, gh = engine.grads(mem, x, h, need_x=free_x)
            opt.step("h", h, gh)
            if free_x:
                opt.step("x", x, gx)
    return x, h


def run(mem, cues, a, lra, bs, steps1=STEPS, steps2=STEPS):
    """Phase 1 once with optimizer a at lra, then phase 2 from its end once per (b, lrb) in
    bs, on the batched engine. Returns [(bits, z, finite)] per (b, lrb), z = h / s."""
    x0 = cues.to(DT).clone()
    _, h1 = phase(mem, x0, torch.zeros(len(x0), mem.P, dtype=DT), free_x=False,
                  name=a, lr=lra, steps=steps1)
    out = []
    for b, lrb in bs:
        xe, he = phase(mem, x0, h1, free_x=True, name=b, lr=lrb, steps=steps2)
        out.append((engine.read(xe), he / mem.s,
                    bool(torch.isfinite(xe).all() and torch.isfinite(he).all())))
    return out


def library_flow(name, lr, steps=STEPS):
    """The `infer` settings of one phase."""
    opt, hp = LIBOPT[name]
    return dict(optimizer=opt, lr=lr, steps=steps, **hp)


def library_run(lib, cues, a, lra, bs, steps1=STEPS, steps2=STEPS):
    """As `run`, through the library (sheaf.infer): phase 1 once, phase 2 once per (b, lrb)."""
    from sheaf import infer
    n = lib.n_pixels
    x1 = infer(lib.sheaf, H.state(lib, cues), free=[lib.hub], cost=lib.cost,
               **library_flow(a, lra, steps1)).x
    out = []
    for b, lrb in bs:
        xs = infer(lib.sheaf, x1, free=list(range(n + 1)), cost=lib.cost,
                   **library_flow(b, lrb, steps2)).x
        x = torch.cat(list(xs[:n]), dim=-1)
        z = xs[lib.hub] / lib.s
        out.append((H.read(x), z, bool(torch.isfinite(x).all() and torch.isfinite(z).all())))
    return out


def paper_form(name, lr, s=6.0):
    """One dynamics' constants in the paper's form (tab:hopfield-steps): eta_x on the pixels
    and eta_z on the code, beta / beta2, eps on the pixels and on the code.

    The hub holds h = s z and every vertex takes the step lr, so a gradient step on h is a
    step lr / s^2 on z (gd and momentum, whose step scales with the gradient). RMSProp and
    Adam divide by sqrt(v) + eps, which scales with the gradient too, so their step on z is
    lr / s and their eps on z is s eps. PyTorch's momentum buffer is the moving average
    divided by 1 - beta, so eta = lr / (1 - beta)."""
    if name == "gd":
        return dict(eta_x=lr, eta_z=lr / s ** 2)
    if name == "momentum":
        eta = lr / (1 - SHAPE["momentum"]["mu"])
        return dict(eta_x=eta, eta_z=eta / s ** 2, beta=SHAPE["momentum"]["mu"])
    if name == "rmsprop":
        hp = SHAPE["rmsprop"]
        return dict(eta_x=lr, eta_z=lr / s, beta2=hp["alpha"], eps_x=hp["eps"],
                    eps_z=s * hp["eps"])
    hp = SHAPE["adam"]
    return dict(eta_x=lr, eta_z=lr / s, beta=hp["b1"], beta2=hp["b2"], eps_x=hp["eps"],
                eps_z=s * hp["eps"])


# ------------------------------------------------------------------------- the jobs

SELECT_LEVELS = (4, 7, 10)


def select_cues(X):
    """The step-selection cues: `corrupt(X, m, trials=10, seed=1)` at m = 4, 7, 10, i.e.
    100 cues per level (10 per digit), disjoint from the held-out set."""
    from . import patterns
    parts = [patterns.corrupt(X, m, trials=10, seed=1) for m in SELECT_LEVELS]
    return torch.cat([c for c, _ in parts]), torch.cat([s for _, s in parts])


def steps_key(scheme, lr, steps=STEPS):
    return f"steps|{scheme}|lr{lr:.6g}|s{steps}"


def grid_key(a, lra, b, lrb, draw, steps1=STEPS, steps2=STEPS):
    return f"grid|{a}@{lra:.6g}|{b}@{lrb:.6g}|s{steps1}+{steps2}|d{draw}"


def run_select(job):
    """One rung of the step selection: dynamics `scheme` in both phases at step lr, through
    the library, on the selection cues. Score = the fraction recalled (None if any state
    is not finite)."""
    import numpy as np
    from . import patterns
    scheme, lr, steps = job
    X = patterns.digits()
    cues, src = select_cues(X)
    lib = H.central_unit(X)
    with np.errstate(all="ignore"):
        r = H.retrieve(lib, cues, phase1=library_flow(scheme, lr, steps),
                       phase2=library_flow(scheme, lr, steps))
    finite = bool(torch.isfinite(r.z).all() and torch.isfinite(r.x).all())
    hit = (r.bits == X[src]).all(1).numpy()
    return dict(key=steps_key(scheme, lr, steps), scheme=scheme, lr=lr, steps=steps,
                finite=finite, select=float(hit.mean()) if finite else None)


def engine_of(a, bs):
    """The library for any job with rmsprop in either phase, the batched engine otherwise."""
    return "library" if "rmsprop" in [a] + [b for b, _ in bs] else "engine"


def run_cell(job):
    """Phase 1 with dynamics a, then phase 2 with each (b, lrb), on one held-out draw.
    Returns one record per cell: recall per flip level."""
    import numpy as np
    from . import patterns, protocol
    a, lra, bs, draw, steps1, steps2 = job
    X = patterns.digits()
    cues, src, lev = protocol.heldout_draw(X, draw)
    eng = engine_of(a, bs)
    with np.errstate(all="ignore"):
        if eng == "library":
            out = library_run(H.central_unit(X), cues, a, lra, bs, steps1, steps2)
        else:
            out = run(engine.central(X), cues, a, lra, bs, steps1, steps2)
    recs = []
    for (b, lrb), (bits, z, finite) in zip(bs, out):
        hit = protocol.hits(X, bits, src)
        recs.append(dict(key=grid_key(a, lra, b, lrb, draw, steps1, steps2), a=a, lra=lra,
                         b=b, lrb=lrb, draw=draw, steps1=steps1, steps2=steps2, engine=eng,
                         finite=finite,
                         recall={str(m): float(hit[lev == m].double().mean())
                                 for m in protocol.LEVELS}))
    return recs
