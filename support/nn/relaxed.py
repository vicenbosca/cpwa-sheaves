"""The numerical-aspects experiments of Appendix D.2: the relaxation gap, the stalk
iteration's curvature, the weight norms, and the fully relaxed arm.

Every run is a regression run of tab:nn-hyper ([2,30,1] or [2,10,8,1], the paraboloid,
20000 steps, recorded every 100), at the cells of `protocol.PAPER`.

    joint_run      one joint-diffusion run as the sweep runs it, optionally with another map
                   optimizer, the simultaneous update, or a map-step hook
    Probe          the hook that measures, at 60 log-spaced outer steps k, the per-pattern
                   relaxation gap Psi_m(A_k) - Psi_m(A*), the top eigenvalue lam_max of the
                   stalk Hessian and lam_max * eta_A / 2, and at 1H ||W2||^2
    NormProbe      the hook that logs ||W_l||^2 of every layer after the first at CAPTURE
    relaxed_curve  1H, no stalk step: before every map step the hidden stalk is set to its
                   exact minimizer a1* = r + e W2^T / (1 + ||W2||^2), then one map step
    relaxed2_curve 2H, the same with the stalks solved to a local minimum by `exact_solve`,
                   warm-started from the previous step's solution (the forward pass at k = 1)
    tune           the map rate of a relaxed arm

At outer step k a hook sees the stalks after the k-th stalk step and the maps the k-th map
gradient is taken at (theta_{k-1}); every number here uses that pairing. Psi_m is the
energy of training pattern m, in the units the stalk step eta_A = hidden_lr / M acts on.
A* is the exact minimizer at 1H and, at 2H, the local minimum `descend` reaches from A_k.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .. import harness as H
from . import arcs as A
from . import protocol as P

ARC = "regression"
STEPS, EVERY = P.ARCS[ARC]["steps"], P.ARCS[ARC]["every"]
BANDS = P.ARCS[ARC]["bands"]
DIMS1 = P.ARCS[ARC]["archs"]["1H"][0]
DIMS2 = P.ARCS[ARC]["archs"]["2H"][0]
HD = tuple(DIMS2[1:-1])                 # the 2H hidden widths (10, 8)

TOL, CAP, REFRESH = 1e-10, 10_000, 100
STALL_WINDOW, STALL_DROP = 1000, 1e-12
KINK_THR = 1e-4             # units this close to their kink join the face of a polish
POLISH_ROUNDS = 20
MAX_NEWTON = 100
FACE_TOL = 1e-12            # exact_solve: units this close to their kink start on it
SIDE_TOL = 1e-12            # multiplier tolerance when deciding to release a kink unit
N_CKPTS = 60
CAPTURE = (10000, STEPS)    # steps whose norms, maps and unit states are kept


def _checkpoints():
    """N_CKPTS distinct log-spaced integer steps in [1, STEPS], STEPS included."""
    n = N_CKPTS
    while True:
        ck = sorted({int(round(v)) for v in np.logspace(0, math.log10(STEPS), n)})
        if len(ck) >= N_CKPTS:
            return ck
        n += 1


CKPTS = _checkpoints()


def rates(arch, method):
    """(eta_A, map learning rate) of the paper's cell of `method`."""
    dt = P.ARCS[ARC]["archs"][arch][1]
    return P.absolute_rates(dt, *P.PAPER[ARC][arch][method])


# ------------------------------------------------------- the stalk problem, explicitly

def maps(sh):
    return [(m.layers[0].weight.detach(), m.layers[0].bias.detach()) for m in sh.source_maps]


def _split(Aflat, dims):
    return list(torch.split(Aflat, dims, dim=-1))


def _parts(Ws, X, Y, Aflat, dims, off=None):
    """(residuals, masks) -- masks[j] is D_j for j = 1..K (index 0 unused).

    `off`, one bool (M, d_{j+1}) per ReLU edge j = 1..K-1 that reads a free stalk, forces
    those units off: the energy on a kink face z_S = 0, where relu(z_S) = 0 either way.
    """
    a = [X] + _split(Aflat, dims) + [Y]
    K = len(Ws) - 1
    res, masks = [], [None]
    for e, (W, b) in enumerate(Ws):
        z = a[e] @ W.T + b
        if e < K:
            m = (z > 0).to(z.dtype)
            if off is not None and e >= 1:
                m = m * ~off[e - 1]
            res.append(a[e + 1] - z * m)
            if e >= 1:
                masks.append(m)
        else:
            res.append(a[e + 1] - z)
            if e >= 1:
                masks.append(torch.ones_like(z))
    return res, masks


def energy_grad(Ws, X, Y, Aflat, dims, off=None):
    """(Psi per pattern (M,), its gradient in the hidden stalks (M, n))."""
    res, masks = _parts(Ws, X, Y, Aflat, dims, off)
    E = 0.5 * sum((r ** 2).sum(-1) for r in res)
    g = [res[j - 1] - (masks[j] * res[j]) @ Ws[j][0] for j in range(1, len(Ws))]
    return E, torch.cat(g, dim=-1)


def hessian(Ws, X, Y, Aflat, dims, off=None):
    """(M, n, n) stalk Hessian in the cell of Aflat."""
    _, masks = _parts(Ws, X, Y, Aflat, dims, off)
    M, n = Aflat.shape
    Hm = torch.zeros(M, n, n, dtype=Aflat.dtype, device=Aflat.device)
    cut = np.concatenate([[0], np.cumsum(dims)])
    eye = lambda d: torch.eye(d, dtype=Aflat.dtype, device=Aflat.device)
    for j in range(1, len(Ws)):
        J = masks[j][:, :, None] * Ws[j][0]                    # (M, d_{j+1}, d_j)
        s = slice(cut[j - 1], cut[j])
        Hm[:, s, s] = eye(dims[j - 1]) + J.transpose(1, 2) @ J
        if j < len(Ws) - 1:
            t = slice(cut[j], cut[j + 1])
            Hm[:, s, t] = -J.transpose(1, 2)
            Hm[:, t, s] = -J
    return Hm


def top_eig(Hm):
    """The largest eigenvalue of each matrix of Hm (M, n, n), (M,)."""
    return torch.linalg.eigh(Hm)[0][:, -1]


def forward_state(Ws, X):
    h, out = X, []
    for W, b in Ws[:-1]:
        h = torch.relu(h @ W.T + b)
        out.append(h)
    return torch.cat(out, dim=-1)


def closed_form_1h(Ws, X, Y):
    """a* = r + e W2^T / (1 + ||W2||^2): the 1H training-regime minimizer."""
    (W1, b1), (W2, b2) = Ws
    r = torch.relu(X @ W1.T + b1)
    e = Y - (r @ W2.T + b2)
    return r + e @ W2 / (1 + (W2 ** 2).sum())


def kink_margin(Ws, Aflat, dims):
    """Per pattern, min |pre-activation| over the ReLUs that read a free stalk (inf at 1H)."""
    a = _split(Aflat, dims)
    z = [a[j - 1] @ Ws[j][0].T + Ws[j][1] for j in range(1, len(Ws) - 1)]
    if not z:
        return torch.full((Aflat.shape[0],), math.inf, dtype=Aflat.dtype)
    return torch.cat(z, dim=-1).abs().min(-1).values


def _face_step(Ws, x, y, A, dims):
    """One active-set step for one pattern: Newton on the current kink face, stopped at the
    first new kink it would cross. Returns (A', crossed?) or (None, False) if singular.

    S = units within KINK_THR of their kink. On {z_S = 0} relu(z_S) = 0 from either side,
    so with those units forced off and every other unit in its current cell the energy is
    a quadratic under linear constraints, minimized by one KKT solve; the step stops where
    a unit outside S would change sign.
    """
    a = _split(A[None], dims)
    zs = [(a[j - 1] @ Ws[j][0].T + Ws[j][1])[0] for j in range(1, len(Ws) - 1)]
    off = [(z.abs() < KINK_THR)[None] for z in zs]
    _, g = energy_grad(Ws, x, y, A[None], dims, off)
    Hm = hessian(Ws, x, y, A[None], dims, off)[0]
    cut = np.concatenate([[0], np.cumsum(dims)])
    n = A.shape[0]
    rows, rhs = [], []
    for j in range(1, len(Ws) - 1):
        for u in torch.nonzero(off[j - 1][0]).flatten().tolist():
            r = torch.zeros(n, dtype=A.dtype)
            r[cut[j - 1]:cut[j]] = Ws[j][0][u]
            rows.append(r)
            rhs.append(-zs[j - 1][u])
    k = len(rows)
    KKT = torch.zeros(n + k, n + k, dtype=A.dtype)
    KKT[:n, :n] = Hm
    if k:
        C = torch.stack(rows)
        KKT[:n, n:], KKT[n:, :n] = C.T, C
    try:
        step = torch.linalg.solve(KKT, torch.cat([-g[0], torch.stack(rhs)]) if k
                                  else -g[0])[:n]
    except RuntimeError:                                        # dependent constraints
        return None, False
    a_new = _split((A + step)[None], dims)
    tau = 1.0
    for j in range(1, len(Ws) - 1):
        z0 = zs[j - 1]
        z1 = (a_new[j - 1] @ Ws[j][0].T + Ws[j][1])[0]
        cross = ~off[j - 1][0] & (torch.sign(z0) * torch.sign(z1) < 0)
        if cross.any():
            tau = min(tau, float((z0[cross] / (z0[cross] - z1[cross])).min()))
    return A + tau * step, tau < 1.0


def face_polish(Ws, X, Y, Acur, E, dims, which):
    """Active-set descent on the kink faces, for the patterns in `which` near a kink: up to
    POLISH_ROUNDS `_face_step`s per pattern, each kept only where the energy drops, stopping
    once a step reaches its face minimizer. Returns (A, E, number of patterns improved)."""
    near = kink_margin(Ws, Acur, dims) < KINK_THR
    idx = torch.nonzero(which & near).flatten().tolist()
    Acur, E = Acur.clone(), E.clone()
    improved = 0
    for i in idx:
        x, y = X[i:i + 1], Y[i:i + 1]
        A, Ei, moved = Acur[i], E[i], False
        for _ in range(POLISH_ROUNDS):
            cand, crossed = _face_step(Ws, x, y, A, dims)
            if cand is None:
                break
            Ec, _ = energy_grad(Ws, x, y, cand[None], dims)
            if not Ec[0] < Ei:
                break
            A, Ei, moved = cand, Ec[0], True
            if not crossed:
                break
        if moved:
            Acur[i], E[i] = A, Ei
            improved += 1
    return Acur, E, improved


def descend(Ws, X, Y, A0, dims):
    """Gradient descent on the hidden stalks, per pattern, maps frozen and X, Y pinned.
    Returns (A, E): where each pattern stopped, and its energy.

    Each pattern steps at 0.9 * 2 / lam_max of its current cell, refreshed every REFRESH
    iterations; a step that raises its energy is rejected and its step halved until the next
    refresh. A pattern stops at ||grad|| <= TOL, when its energy falls by less than
    STALL_DROP over STALL_WINDOW iterations (a minimum on a ReLU kink), or at CAP iterations.
    Every STALL_WINDOW iterations the patterns still moving get `face_polish` (2H only).
    """
    Acur = A0.clone()
    E, g = energy_grad(Ws, X, Y, Acur, dims)
    active = ~(g.norm(dim=-1) <= TOL)
    E_then = E.clone()
    it = 0
    while bool(active.any()) and it < CAP:
        if it % REFRESH == 0:
            eta = 1.8 / top_eig(hessian(Ws, X, Y, Acur, dims))
        An = Acur - (eta * active)[:, None] * g
        En, gn = energy_grad(Ws, X, Y, An, dims)
        rise = active & (En > E + 1e-12 * E.abs())
        ok = active & ~rise
        Acur = torch.where(ok[:, None], An, Acur)
        E = torch.where(ok, En, E)
        g = torch.where(ok[:, None], gn, g)
        eta = torch.where(rise, eta / 2, eta)
        it += 1
        active = active & ~(g.norm(dim=-1) <= TOL)
        if it % STALL_WINDOW == 0:
            if len(Ws) > 2:
                Acur, E, n_acc = face_polish(Ws, X, Y, Acur, E, dims, active)
                if n_acc:
                    _, g = energy_grad(Ws, X, Y, Acur, dims)
                    active = active & ~(g.norm(dim=-1) <= TOL)
            active = active & ~(E_then - E < STALL_DROP)
            E_then = E.clone()
    return Acur, E


# ---------------------------------------------------------------- the 2H exact solver

def _pieces(Ws, X, Y, Aflat, on):
    """Gradient and Hessian of the quadratic of one piece: units with `on` pass z, the rest
    (off side and kink set) output 0. Returns (g, Hm, z, a2)."""
    (W1, b1), (W2, b2), (W3, b3) = Ws
    a1, a2 = Aflat[:, :HD[0]], Aflat[:, HD[0]:]
    m = on.to(Aflat.dtype)
    z = a1 @ W2.T + b2
    res0 = a1 - torch.relu(X @ W1.T + b1)
    res1 = a2 - m * z
    res2 = Y - (a2 @ W3.T + b3)
    g = torch.cat([res0 - (m * res1) @ W2, res1 - res2 @ W3], dim=-1)
    M, n = Aflat.shape
    J = m[:, :, None] * W2                                    # (M, 8, 10)
    Hm = torch.zeros(M, n, n, dtype=Aflat.dtype)
    Hm[:, :HD[0], :HD[0]] = torch.eye(HD[0], dtype=Aflat.dtype) + J.transpose(1, 2) @ J
    Hm[:, :HD[0], HD[0]:] = -J.transpose(1, 2)
    Hm[:, HD[0]:, :HD[0]] = -J
    Hm[:, HD[0]:, HD[0]:] = torch.eye(HD[1], dtype=Aflat.dtype) + W3.T @ W3
    return g, Hm, z, a2


@torch.no_grad()
def exact_solve(Ws, X, Y, A0):
    """Active-set Newton on the 2H stalk energy, per pattern.

    The energy is piecewise quadratic, the piece fixed by the signs of the second layer's
    pre-activations z = W2 a1 + b2. Each pattern keeps a set S of units held on their kink
    (z_i = 0) and a side for every other unit, solves the equality-constrained quadratic of
    that piece (one batched KKT solve), stops at the first unit that would cross its kink
    (which then joins S), and at a piece's minimizer releases a unit of S if a first-order
    move into either side lowers the energy. It ends where no such move exists, a local
    minimum. A pattern that has not ended after MAX_NEWTON iterations finishes under
    `descend`.

    Returns (A, E, iterations per pattern, on-kink mask = S nonempty at the end,
    number of patterns finished by `descend`)."""
    (_, _), (W2, b2), _ = Ws
    M, n = A0.shape
    k = HD[1]
    Aflat = A0.clone()
    z = Aflat[:, :HD[0]] @ W2.T + b2
    S = z.abs() < FACE_TOL
    side = z > 0
    done = torch.zeros(M, dtype=torch.bool)
    iters = torch.zeros(M, dtype=torch.long)
    C = torch.zeros(k, n, dtype=A0.dtype)
    C[:, :HD[0]] = W2
    for _ in range(MAX_NEWTON):
        act = ~done
        if not bool(act.any()):
            break
        idx = torch.nonzero(act).flatten()
        Ai, Si, sd = Aflat[idx], S[idx], side[idx]
        g, Hm, zi, a2 = _pieces(Ws, X[idx], Y[idx], Ai, sd & ~Si)
        s = Si.to(A0.dtype)
        KKT = torch.zeros(len(idx), n + k, n + k, dtype=A0.dtype)
        KKT[:, :n, :n] = Hm
        KKT[:, :n, n:] = C.T[None] * s[:, None, :]
        KKT[:, n:, :n] = C[None] * s[:, :, None]
        KKT[:, n:, n:] = torch.diag_embed(1 - s)
        rhs = torch.cat([-g, -s * zi], dim=-1)
        sol = torch.linalg.solve(KKT, rhs)
        d, mu = sol[:, :n], sol[:, n:]
        z1 = (Ai[:, :HD[0]] + d[:, :HD[0]]) @ W2.T + b2
        # a unit off the face may not leave its side; stop at the first that would
        viol = ~Si & ((sd & (z1 < 0)) | (~sd & (z1 > 0)))
        frac = torch.where(viol, zi / (zi - z1), torch.full_like(zi, 2.0))
        tau, first = frac.min(dim=-1)
        crossed = tau <= 1.0
        tau = torch.where(crossed, tau.clamp(0.0, 1.0), torch.ones_like(tau))
        Anew = Ai + tau[:, None] * d
        iters[idx] += 1
        # crossing: the unit lands on its kink and joins S
        S_new = Si.clone()
        S_new[crossed, first[crossed]] = True
        # piece minimizer reached: release one kink unit if a side is downhill
        a2n = Anew[:, HD[0]:]
        neg = Si & (mu < -SIDE_TOL)                         # into z < 0 lowers the energy
        pos = Si & (mu + a2n > SIDE_TOL)                     # into z > 0 lowers the energy
        score = torch.where(neg, -mu, torch.zeros_like(mu)).maximum(
            torch.where(pos, mu + a2n, torch.zeros_like(mu)))
        release = ~crossed & (neg | pos).any(-1)
        if bool(release.any()):
            r = torch.nonzero(release).flatten()
            u = score[r].argmax(-1)
            S_new[r, u] = False
            sd = sd.clone()
            sd[r, u] = pos[r, u]
        finished = ~crossed & ~release
        Aflat[idx], S[idx], side[idx] = Anew, S_new, sd
        done[idx] = finished
    fallback = int((~done).sum())
    if fallback:
        r = torch.nonzero(~done).flatten()
        Aflat[r] = descend(Ws, X[r], Y[r], Aflat[r], HD)[0]
        z = Aflat[:, :HD[0]] @ W2.T + b2
        S[r] = z[r].abs() < 1e-8
    E, _ = energy_grad(Ws, X, Y, Aflat, HD)
    return Aflat, E, iters, S.any(-1), fallback


# ---------------------------------------------------------------------- the probes

def _mm(v):
    v = v.detach()
    return float(v.median()), float(v.max())


def weight_norms(sh):
    """[(f"W{l}_sq", ||W_l||^2)] for the layers l >= 2."""
    return [(f"W{l}_sq", float((W ** 2).sum())) for l, (W, _) in enumerate(maps(sh), start=1)
            if l >= 2]


class Probe:
    """A `before_map_step` hook: rows [k, metric, median, max over the training patterns] at
    the outer steps `steps`. 1H: energy, lam_max, ratio = lam_max * eta_A / 2,
    gap = Psi(A_k) - Psi(A*), W2_sq and balance = ||(W1, b1)||^2 - ||W2||^2. 2H: energy,
    lam_max, ratio and gap_Ak = Psi(A_k) - Psi(A*)."""

    def __init__(self, depth, eta, X, Y, steps=CKPTS):
        self.depth, self.eta, self.X, self.Y = depth, eta, X, Y
        self.steps = set(steps)
        self.sheaf, self.rows, self.k = None, [], 0

    def row(self, metric, med, mx=None):
        self.rows.append([self.k, metric, med, med if mx is None else mx])

    def __call__(self, sheaf, codes):
        with torch.no_grad():
            self.sheaf = sheaf
            self.k += 1
            if self.k in self.steps:
                self.dims = [c.shape[-1] for c in codes]
                self.checkpoint(torch.cat([c.detach() for c in codes], dim=-1).clone())

    def checkpoint(self, A_k):
        Ws, X, Y, dims = maps(self.sheaf), self.X, self.Y, self.dims
        E_k, _ = energy_grad(Ws, X, Y, A_k, dims)
        self.row("energy", *_mm(E_k))
        lam = top_eig(hessian(Ws, X, Y, A_k, dims))
        self.row("lam_max", *_mm(lam))
        self.row("ratio", *_mm(lam * self.eta / 2))
        if self.depth == "1H":
            E_star, _ = energy_grad(Ws, X, Y, closed_form_1h(Ws, X, Y), dims)
            self.row("gap", *_mm(E_k - E_star))
            (W1, b1), (W2, _) = Ws
            w2 = float((W2 ** 2).sum())
            self.row("W2_sq", w2)
            self.row("balance", float((W1 ** 2).sum() + (b1 ** 2).sum()) - w2)
        else:
            _, E_star = descend(Ws, X, Y, A_k, dims)
            self.row("gap_Ak", *_mm(E_k - E_star))


class NormProbe(Probe):
    """A `before_map_step` hook logging `weight_norms` at CAPTURE."""

    def __init__(self, depth, eta, X, Y):
        super().__init__(depth, eta, X, Y, CAPTURE)

    def checkpoint(self, A_k):
        for metric, v in weight_norms(self.sheaf):
            self.row(metric, v)


# ----------------------------------------------------------------- joint-diffusion runs

def joint_run(arch, method, seed, *, map_optimizer=None, update="sequential", hook=None):
    """One regression run at the paper's cell of `method`, as the sweep runs it: the fields
    of `arcs.outcome` plus baseline, score and seconds. `map_optimizer` replaces the
    method's map optimizer (same rates and hyperparameters); `update` and `hook` reach
    train_joint."""
    from sheaf.network import train_curve
    dims = P.ARCS[ARC]["archs"][arch][0]
    stalk, map_lr = rates(arch, method)
    train_test, _ = A.data(ARC)
    M = train_test[0].shape[0]
    t0 = time.perf_counter()
    _, hist = train_curve(dims, STEPS, train_test, hidden_optimizer="gd",
                          hidden_lr=stalk * M, map_optimizer=map_optimizer or method,
                          map_lr=map_lr, map_hparams=P.MAP_HPARAMS[method], seed=seed,
                          every=EVERY, update=update, before_map_step=hook)
    rec = A.outcome(hist)
    rec["baseline"] = A.r6(float(train_test[1].var(unbiased=False).item()))
    rec["score"] = rec["test"]
    rec["seconds"] = A.r6(time.perf_counter() - t0)
    return rec


def sweep_key(arch, method, seed):
    """The sweep's key of the recorded run of `method` (the variant runs reuse its cell)."""
    cell = P.PAPER[ARC][arch]["adam" if method == "adam_nobc" else method]
    return A.key(A.job(ARC, arch, method, *cell, seed))


def variant_key(j):
    exp, arch, method, seed = j
    return f"{exp}|v1|{sweep_key(arch, method, seed)}"


def variant_job(j):
    """Worker: E1 = Adam on the maps without bias correction ("adam_nobc", at the Adam cell
    and constants); E2 = the simultaneous update at the paper's cell."""
    exp, arch, method, seed = j
    if exp == "e1":
        rec = joint_run(arch, "adam", seed, map_optimizer="adam_nobc")
    else:
        rec = joint_run(arch, method, seed, update="simultaneous")
    return {"key": variant_key(j), "exp": exp, "arch": arch, "arm": method, "seed": seed,
            **rec}


def gap_key(j):
    arch, method, seed = j
    return f"relax|v1|{sweep_key(arch, method, seed)}"


def norms_key(j):
    arch, method, seed = j
    return f"norms|v2|{sweep_key(arch, method, seed)}"


def probe_job(j, probe_cls=Probe, key=gap_key, steps=None):
    """Worker: one run at the paper's cell under a probe; the record holds its rows. `steps`
    replaces the probe's own steps."""
    arch, method, seed = j
    train_test, _ = A.data(ARC)
    eta = rates(arch, method)[0]
    probe = probe_cls(arch, eta, train_test[0], train_test[1])
    if steps is not None:
        probe.steps = set(steps)
    rec = joint_run(arch, method, seed, hook=probe)
    return {"key": key(j), "depth": arch, "optimizer": method, "seed": seed, "eta_A": eta,
            "status": rec["status"], "train": rec["train"], "test": rec["test"],
            "seconds": rec["seconds"], "rows": probe.rows}


def norms_job(j):
    return probe_job(j, NormProbe, key=norms_key)


def lagnorms_key(j):
    method, seed = j
    return f"lagnorms|v1|{method}|{seed}"


def lagnorms_job(j):
    """Worker: one 1H run at the paper's cell under NormProbe (the norms of the lagged arm)."""
    method, seed = j
    rec = probe_job(("1H", method, seed), NormProbe, key=lambda _: lagnorms_key(j))
    rec["norms"] = rec.pop("rows")
    return rec


# --------------------------------------------------------------- the relaxed 1H arm

MULTS = (0.1, 1 / 3, 1.0, 3.0, 10.0)
MAX_EXTEND = 3


def relaxed_curve(method, map_lr, seed, on_capture=None):
    """Train [2,30,1] by relaxed activations; (sheaf, hist) shaped like network.train_curve's,
    plus `norms` = [step, metric, value] rows at CAPTURE, taken at theta_{k-1} (the maps the
    k-th map step differentiates), where on_capture(k, sheaf) is also called."""
    from sheaf.dynamics import make_optimizer
    from sheaf.network import feedforward_sheaf, forward, mse, supervised_state
    (Xa, Ya, Xb, Yb), _ = A.data(ARC)
    torch.manual_seed(seed)
    sh = feedforward_sheaf(DIMS1)
    params = [p for p in sh.parameters() if p.requires_grad]
    opt = make_optimizer(params, method, map_lr, **P.MAP_HPARAMS[method])
    hist = {"step": [], "train": [], "test": []}
    norms = []

    def sample(k):
        if k % EVERY and k != STEPS:
            return
        with torch.no_grad():
            hist["step"].append(k)
            hist["train"].append(mse(forward(sh, Xa), Ya).item())
            hist["test"].append(mse(forward(sh, Xb), Yb).item())

    sample(0)
    for k in range(1, STEPS + 1):
        with torch.no_grad():
            a = closed_form_1h(maps(sh), Xa, Ya)
            if k in CAPTURE:
                norms += [[k, m, v] for m, v in weight_norms(sh)]
                if on_capture is not None:
                    on_capture(k, sh)
        opt.zero_grad()
        loss = sh.energy(supervised_state(sh, Xa, Ya, hidden=[a])).mean()
        loss.backward()
        opt.step()
        sample(k)
        if not math.isfinite(hist["train"][-1]) or not math.isfinite(loss.item()):
            hist["train"].append(float("nan"))      # make the failure visible to the status
            break
    hist["norms"] = norms
    return sh, hist


def relaxed1_key(j):
    method, mult, seed = j
    return f"relaxed|v1|1H|{method}|{mult:.6g}|{seed}|{STEPS}|{EVERY}"


def _capture_1h(maps_, units, Xa, Xb):
    """on_capture for the 1H report runs: the maps and each hidden unit's |v_i| = |W2[i]|
    and whether it is dead (pre-activation <= 0 on every training / test input)."""
    def on(k, sh):
        l1, l2 = sh.source_maps[0].layers[0], sh.source_maps[1].layers[0]
        W1, b1, W2 = l1.weight, l1.bias, l2.weight
        maps_[str(k)] = {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2[0].tolist(),
                         "b2": float(l2.bias[0])}
        units.append([k, {"v": W2[0].abs().tolist(),
                          "dead": ((Xa @ W1.T + b1) <= 0).all(0).tolist(),
                          "dead_test": ((Xb @ W1.T + b1) <= 0).all(0).tolist()}])
    return on


def relaxed1_job(j, *, capture=False):
    """Worker: one relaxed 1H run at `mult` x the paper's map rate. With `capture`, the
    record also holds the maps and unit states at CAPTURE."""
    method, mult, seed = j
    lr = mult * rates("1H", method)[1]
    (Xa, Ya, Xb, _), _ = A.data(ARC)
    maps_, units = {}, []
    t0 = time.perf_counter()
    _, hist = relaxed_curve(method, lr, seed,
                            on_capture=_capture_1h(maps_, units, Xa, Xb) if capture else None)
    rec = {"key": relaxed1_key(j), "arch": "1H", "optimizer": method, "mult": mult,
           "map_lr": lr, "seed": seed, **A.outcome(hist),
           "baseline": A.r6(float(Ya.var(unbiased=False).item())), "norms": hist["norms"]}
    rec["score"] = rec["test"]
    if capture:
        rec["maps"], rec["units"] = maps_, units
    rec["seconds"] = A.r6(time.perf_counter() - t0)
    return rec


def relaxed1_report_job(j):
    return relaxed1_job(j, capture=True)


# --------------------------------------------------------------- the relaxed 2H arm

def unit_stats_2h(sh, Xtr, Xte):
    """Output-layer units (the second hidden layer): u_i = (W2[i,:], b2[i]), v_i = W3[i];
    dead = its ReLU outputs 0 along the forward pass on every train (test) input."""
    (W1, b1), (W2, b2), (W3, _) = maps(sh)

    def dead(X):
        h1 = torch.relu(X @ W1.T + b1)
        return ((h1 @ W2.T + b2) <= 0).all(dim=0)
    return {"u": torch.cat([W2, b2[:, None]], 1).norm(dim=1).tolist(),
            "v": W3[0].abs().tolist(), "dead": dead(Xtr).tolist(),
            "dead_test": dead(Xte).tolist()}


def relaxed2_curve(method, map_lr, seed, steps=STEPS):
    """Train [2,10,8,1] by relaxed activations (`exact_solve` before every map step);
    hist also holds `norms` and `units` at CAPTURE and the solver's statistics."""
    from sheaf.dynamics import make_optimizer
    from sheaf.network import feedforward_sheaf, forward, mse, supervised_state
    (Xa, Ya, Xb, Yb), _ = A.data(ARC)
    torch.manual_seed(seed)
    sh = feedforward_sheaf(DIMS2)
    params = [p for p in sh.parameters() if p.requires_grad]
    opt = make_optimizer(params, method, map_lr, **P.MAP_HPARAMS[method])
    hist = {"step": [], "train": [], "test": []}
    norms, units = [], []
    it_hist = np.zeros(MAX_NEWTON + 2, dtype=np.int64)
    n_kink = n_solves = n_fallback = 0
    Aprev = None

    def sample(k):
        if k % EVERY and k != steps:
            return
        with torch.no_grad():
            hist["step"].append(k)
            hist["train"].append(mse(forward(sh, Xa), Ya).item())
            hist["test"].append(mse(forward(sh, Xb), Yb).item())

    sample(0)
    for k in range(1, steps + 1):
        with torch.no_grad():
            Ws = maps(sh)
            warm = forward_state(Ws, Xa) if Aprev is None else Aprev
            Astar, E, its, kink, fb = exact_solve(Ws, Xa, Ya, warm)
            it_hist += np.bincount(its.numpy(), minlength=MAX_NEWTON + 2)[:MAX_NEWTON + 2]
            n_kink += int(kink.sum())
            n_solves += len(kink)
            n_fallback += fb
            if k in CAPTURE:
                norms += [[k, m, v] for m, v in weight_norms(sh)]
                units.append([k, unit_stats_2h(sh, Xa, Xb)])
        if not bool(torch.isfinite(Astar).all()):
            hist["train"].append(float("nan"))
            break
        opt.zero_grad()
        hidden = list(torch.split(Astar, HD, -1))
        loss = sh.energy(supervised_state(sh, Xa, Ya, hidden=hidden)).mean()
        loss.backward()
        opt.step()
        Aprev = Astar
        sample(k)
        if not np.isfinite(hist["train"][-1]):
            break
    cum = np.cumsum(it_hist)
    median_it = int(np.searchsorted(cum, cum[-1] / 2)) if cum[-1] else None
    mean_it = float((it_hist * np.arange(len(it_hist))).sum() / max(cum[-1], 1))
    hist.update(norms=norms, units=units,
                solve={"median_iters": median_it, "mean_iters": mean_it,
                       "kink_share": n_kink / max(n_solves, 1), "fallback": n_fallback,
                       "solves": n_solves})
    return sh, hist


def relaxed2_key(j):
    method, mult, seed = j[:3]
    return f"relaxed2h|v1|{method}|{mult:.6g}|{seed}|{STEPS}|{EVERY}"


def relaxed2_job(j, steps=STEPS):
    """Worker: one relaxed 2H run at `mult` x the paper's map rate."""
    method, mult, seed = j
    lr = mult * rates("2H", method)[1]
    (_, Ya, _, _), _ = A.data(ARC)
    t0 = time.perf_counter()
    _, hist = relaxed2_curve(method, lr, seed, steps=steps)
    rec = {"key": relaxed2_key(j), "arch": "2H", "optimizer": method, "mult": mult,
           "map_lr": lr, "seed": seed, **A.outcome(hist),
           "baseline": A.r6(float(Ya.var(unbiased=False).item())),
           "norms": hist["norms"], "units": hist["units"], "solve": hist["solve"]}
    rec["score"] = rec["test"]
    rec["seconds"] = A.r6(time.perf_counter() - t0)
    return rec


# --------------------------------------------------------------- tuning a relaxed arm

def grid(n_lo, n_hi):
    """MULTS extended n_lo half-decades down and n_hi up."""
    out, m = [], MULTS[0]
    for i in range(n_lo):
        m = m / 3 if i % 2 == 0 else m * 3 / 10
        out.insert(0, m)
    out += list(MULTS)
    m = MULTS[-1]
    for i in range(n_hi):
        m = m * 3 if i % 2 == 0 else m * 10 / 3
        out.append(m)
    return [round(x, 10) for x in out]


def _cells(have, key, method, grid_, seeds):
    """{mult: median or None} -- None when any run on those seeds is unusable or missing."""
    out = {}
    for g in grid_:
        vals, bad = H.cell(have, [(method, g, s) for s in seeds], key=key, field="score",
                           reject=A.collapsed)
        out[g] = None if bad or len(vals) < len(seeds) else H.median(vals)
    return out


def tune(run, key):
    """The map rate of a relaxed arm, per method: {method: {"grid", "mult", "screen_median",
    "edge", "extensions"}}, `mult` a multiple of the paper's map rate.

    Each round: the grid on rank seed 100; the best LADDER cells with no unusable run there
    go on to all of 100-104, re-ordered by median and dropped on any unusable run; those run
    on screen seeds 400-429, where a cell fails on any unusable run (failed, or collapsed:
    final train MSE >= Var(Y)); the lowest screen median wins, ladder position breaking ties,
    if every run on seeds 42-44 is usable, else the next. The grid starts at MULTS; a pick at
    an end of it adds one half-decade beyond and the round repeats, at most MAX_EXTEND times.

    `run(jobs, label)` returns the records keyed by `key`: it runs what is missing, or, to
    replay the selection, only looks them up.
    """
    rank, screen, health = BANDS["rank"], BANDS["screen"], P.HEALTH_SEEDS
    state = {m: {"n_lo": 0, "n_hi": 0, "done": False} for m in P.METHODS}
    picks = {}
    for _ in range(MAX_EXTEND + 1):
        todo = [m for m in P.METHODS if not state[m]["done"]]
        if not todo:
            break
        grids = {m: grid(state[m]["n_lo"], state[m]["n_hi"]) for m in todo}
        have = run([(m, g, rank[0]) for m in todo for g in grids[m]], "rank grid")
        ladders = {m: P.ladder(_cells(have, key, m, grids[m], rank[:1])) for m in todo}
        have = run([(m, g, s) for m in todo for g in ladders[m] for s in rank[1:]],
                   "rank runoff")
        ladders = {m: P.ladder(_cells(have, key, m, ladders[m], rank)) for m in todo}
        have = run([(m, g, s) for m in todo for g in ladders[m] for s in screen], "screen")
        for m in todo:
            sc = _cells(have, key, m, ladders[m], screen)
            passing = [(v, pos, g, True) for pos, (g, v) in
                       enumerate((g, sc[g]) for g in ladders[m]) if v is not None]
            chosen = None
            while passing:
                cand = P.pick(passing)
                hv = run([(m, cand[2], s) for s in health], f"health {m}")
                if _cells(hv, key, m, [cand[2]], health)[cand[2]] is not None:
                    chosen = cand
                    break
                passing.remove(cand)
            g_ = grids[m]
            edge = None if chosen is None else (
                "low" if chosen[2] == g_[0] else "high" if chosen[2] == g_[-1] else None)
            picks[m] = {"grid": g_, "mult": None if chosen is None else chosen[2],
                        "screen_median": None if chosen is None else chosen[0],
                        "edge": edge, "extensions": state[m]["n_lo"] + state[m]["n_hi"]}
            if edge == "low":
                state[m]["n_lo"] += 1
            elif edge == "high":
                state[m]["n_hi"] += 1
            else:
                state[m]["done"] = True
    return picks
