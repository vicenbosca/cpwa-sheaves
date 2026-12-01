"""The numerical-aspects experiments of Appendix D.2: the relaxation gap, the stalk
iteration's curvature, the weight norms, and the fully relaxed arm.

Every run is a regression run of tab:nn-hyper ([2,30,1] or [2,10,8,1], the paraboloid,
20000 steps, recorded every 100), at the cells of `protocol.SHIPPED`.

    joint_run      one joint-diffusion run, exactly as the sweep runs it (`arcs.run_one`'s
                   training call), optionally with another map optimizer, the simultaneous
                   update, or a map-step hook
    Probe          the hook that measures, at ~60 log-spaced outer steps k, the per-pattern
                   relaxation gap Psi_m(A_k) - Psi_m(A*), the top eigenvalue lam_max of the
                   stalk Hessian and lam_max * eta_A / 2, and at 1H ||W2||^2
    NormProbe      the hook that logs every layer's ||W_l||^2, ||b_l||^2 at the same steps
                   and at k = 10000
    relaxed_curve  1H, no stalk step: before every map step the hidden stalk is set to its
                   exact minimizer a1* = r + e W2^T / (1 + ||W2||^2), then one map step
    relaxed2_curve 2H, the same with the stalks solved to a local minimum by `exact_solve`,
                   warm-started from the previous step's solution (the forward pass at k = 1)
    tune           the map rate of a relaxed arm, by the sweep's protocol

At outer step k a hook sees the stalks after the k-th stalk step and the maps the k-th map
gradient is taken at (theta_{k-1}); every number here uses that pairing. Psi_m is the
energy of training pattern m, in the units the stalk step eta_A = hidden_lr / M acts on.

THE STALK PROBLEM. On the path network with edges e = 0..K (ReLU source maps except the
last, affine; identity targets), a_0 = x, a_{K+1} = y pinned, res_e = a_{e+1} - F_e(a_e)
and Psi = 1/2 sum_e ||res_e||^2. With J_j = D_j W_j (D_K = I),
    dPsi/da_j = res_{j-1} - J_j^T res_j,   H_jj = I + J_j^T J_j,   H_{j,j+1} = -J_j^T,
exact inside a ReLU cell. 1H: A* in closed form. 2H: A* by `descend` -- per-pattern
gradient descent at step 0.9 * 2 / lam_max of the current cell, refreshed every 100
iterations, a step that raises a pattern's energy rejected and that pattern's step halved
until the next refresh; a pattern stops at ||grad|| <= 1e-10, when its energy fell by less
than 1e-12 over 1000 iterations (a minimum on a ReLU kink), or at 10000 iterations; every
1000 iterations the still-active patterns near a kink get an exact active-set step on their
kink face (`face_polish`), kept only where it lowers the energy. The probe solves from A_k
and from the forward pass in one batch and reports the gap from A_k.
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
HD = tuple(P.ARCS[ARC]["archs"]["2H"][0][1:-1])     # the 2H hidden widths (10, 8)

TOL, CAP, REFRESH = 1e-10, 10_000, 100
STALL_WINDOW, STALL_DROP = 1000, 1e-12
KINK_THR = 1e-4             # units this close to their kink join the face of a polish
POLISH_ROUNDS = 20
NORM_WINDOW_START = 10000   # the norms' growth window is [10000, STEPS]
MAX_NEWTON = 100
SIDE_TOL = 1e-12            # multiplier tolerance when deciding to release a kink unit


def _checkpoints(target=60):
    """~`target` unique log-spaced integers in [1, STEPS], STEPS included."""
    n = target
    while True:
        ck = sorted({int(round(v)) for v in np.logspace(0, math.log10(STEPS), n)})
        if len(ck) >= target:
            return ck
        n += 1


CKPTS = _checkpoints()
CKPT_SET = set(CKPTS)
NORM_STEPS = CKPT_SET | {NORM_WINDOW_START}


def eta_A(arch, method):
    """The per-pattern stalk step of a shipped cell."""
    dims, dt = P.ARCS[ARC]["archs"][arch]
    return P.absolute_rates(dt, *P.SHIPPED[ARC][arch][method])[0]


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
    lam, V = torch.linalg.eigh(Hm)
    return lam[:, -1], V[:, :, -1]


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
    """Per pattern, min |pre-activation| over the ReLUs that read a FREE stalk (inf at 1H)."""
    a = _split(Aflat, dims)
    z = [a[j - 1] @ Ws[j][0].T + Ws[j][1] for j in range(1, len(Ws) - 1)]
    if not z:
        return torch.full((Aflat.shape[0],), math.inf, dtype=Aflat.dtype)
    return torch.cat(z, dim=-1).abs().min(-1).values


def _face_step(Ws, x, y, A, dims, thr):
    """One active-set step for ONE pattern: Newton on the current kink face, stopped at the
    first new kink it would cross. Returns (A', crossed?) or (None, False) if singular.

    S = units within `thr` of their kink. On {z_S = 0} relu(z_S) = 0 from either side, so
    with those units forced off and every other unit in its current cell the energy is an
    exact quadratic under linear constraints, and one KKT solve gives its minimizer. The
    segment towards it stays inside that piece until some unit outside S changes sign, so
    stopping there makes the step an exact descent and lands that unit on its kink.
    """
    a = _split(A[None], dims)
    zs = [(a[j - 1] @ Ws[j][0].T + Ws[j][1])[0] for j in range(1, len(Ws) - 1)]
    off = [(z.abs() < thr)[None] for z in zs]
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


def face_polish(Ws, X, Y, Acur, E, dims, which, thr=KINK_THR, rounds=POLISH_ROUNDS):
    """Active-set descent on the kink faces, for the patterns in `which` near a kink.

    Up to `rounds` `_face_step`s per pattern, each kept only where the TRUE energy drops,
    stopping once a step reaches its face minimizer without crossing a new kink.
    Returns (A, E, number of patterns improved).
    """
    near = kink_margin(Ws, Acur, dims) < thr
    idx = torch.nonzero(which & near).flatten().tolist()
    Acur, E = Acur.clone(), E.clone()
    improved = 0
    for i in idx:
        x, y = X[i:i + 1], Y[i:i + 1]
        A, Ei, moved = Acur[i], E[i], False
        for _ in range(rounds):
            cand, crossed = _face_step(Ws, x, y, A, dims, thr)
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


def descend(Ws, X, Y, A0, dims, tol=TOL, cap=CAP, refresh=REFRESH, window=STALL_WINDOW,
            stall=STALL_DROP):
    """Per-pattern GD on the stalks alone, maps frozen, X and Y pinned (see the module
    docstring for the step, stopping and polish rules).

    Returns (A, E, |grad|, iterations, status, patterns polished, last_drop): status 0 =
    gradient tolerance, 1 = stalled, 2 = at the cap; last_drop = a capped pattern's energy
    drop over its last window.
    """
    Acur = A0.clone()
    E, g = energy_grad(Ws, X, Y, Acur, dims)
    status = torch.where(g.norm(dim=-1) <= tol, 0, -1)
    E_then, last_drop = E.clone(), torch.zeros_like(E)
    it, polished = 0, 0
    while bool((status < 0).any()) and it < cap:
        active = status < 0
        if it % refresh == 0:
            eta = 1.8 / top_eig(hessian(Ws, X, Y, Acur, dims))[0]
        An = Acur - (eta * active)[:, None] * g
        En, gn = energy_grad(Ws, X, Y, An, dims)
        rise = active & (En > E + 1e-12 * E.abs())
        ok = active & ~rise
        Acur = torch.where(ok[:, None], An, Acur)
        E = torch.where(ok, En, E)
        g = torch.where(ok[:, None], gn, g)
        eta = torch.where(rise, eta / 2, eta)
        it += 1
        status = torch.where(active & (g.norm(dim=-1) <= tol), 0, status)
        if it % window == 0:
            if len(Ws) > 2:
                Acur, E, n_acc = face_polish(Ws, X, Y, Acur, E, dims, status < 0)
                if n_acc:
                    polished += n_acc
                    _, g = energy_grad(Ws, X, Y, Acur, dims)
                    status = torch.where((status < 0) & (g.norm(dim=-1) <= tol), 0, status)
            last_drop = torch.where(status < 0, E_then - E, last_drop)
            status = torch.where((status < 0) & (E_then - E < stall), 1, status)
            E_then = E.clone()
    status = torch.where(status < 0, 2, status)
    return Acur, E, g.norm(dim=-1), it, status, polished, last_drop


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
def exact_solve(Ws, X, Y, A0, face_tol=1e-12, max_iter=MAX_NEWTON):
    """Active-set Newton on the 2H stalk energy, per pattern.

    The energy is piecewise quadratic, the piece fixed by the signs of the second layer's
    pre-activations z = W2 a1 + b2. Each pattern keeps a set S of units held on their kink
    (z_i = 0, relu = 0 from either side) and a side for every other unit, solves the
    equality-constrained quadratic of that piece exactly (one batched KKT solve), stops at
    the first unit that would cross its kink (which then joins S), and at a piece's
    minimizer releases a unit of S if a first-order move into either side lowers the
    energy. It ends where no such move exists, a local minimum. A pattern that has not
    ended after `max_iter` iterations finishes under `descend` (counted).

    Returns (A, E, iterations per pattern, on-kink mask = S nonempty at the end,
    number of patterns finished by the fallback descent)."""
    (_, _), (W2, b2), _ = Ws
    M, n = A0.shape
    k = HD[1]
    Aflat = A0.clone()
    z = Aflat[:, :HD[0]] @ W2.T + b2
    S = z.abs() < face_tol
    side = z > 0
    done = torch.zeros(M, dtype=torch.bool)
    iters = torch.zeros(M, dtype=torch.long)
    C = torch.zeros(k, n, dtype=A0.dtype)
    C[:, :HD[0]] = W2
    for _ in range(max_iter):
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
        Ar = descend(Ws, X[r], Y[r], Aflat[r], HD)[0]
        Aflat[r] = Ar
        z = Aflat[:, :HD[0]] @ W2.T + b2
        S[r] = z[r].abs() < 1e-8
    E, _ = energy_grad(Ws, X, Y, Aflat, HD)
    return Aflat, E, iters, S.any(-1), fallback


# ---------------------------------------------------------------------- the probes

def _mm(v):
    v = v.detach()
    return float(v.median()), float(v.max())


def layer_norms(sh):
    """{metric: value}: ||W_l||^2 and ||b_l||^2 per layer l = 1..L, and the balances
    ||(W_l, b_l)||^2 - ||W_{l+1}||^2 for l = 1..L-1."""
    out, Ws = {}, maps(sh)
    for l, (W, b) in enumerate(Ws, start=1):
        out[f"W{l}_sq"], out[f"b{l}_sq"] = float((W ** 2).sum()), float((b ** 2).sum())
    for l in range(1, len(Ws)):
        out[f"bal{l}{l + 1}"] = out[f"W{l}_sq"] + out[f"b{l}_sq"] - out[f"W{l + 1}_sq"]
    return out


class Probe:
    """A `before_map_step` hook: per-checkpoint rows [k, metric, median, max] over patterns.

    Rows at 1H: energy, lam_max, ratio = lam_max * eta_A / 2, gap = Psi(A_k) - Psi(A*),
    dist = ||A_k - A*||, W2_sq, balance = ||(W1, b1)||^2 - ||W2||^2. At 2H: energy,
    lam_max, ratio, the gap and distance from both starts (gap_Ak, gap_fwd, dist_Ak,
    dist_fwd), starts_dE / starts_agree / starts_dA, and the solve counts (stalled,
    stalled_on_kink, unconverged, solve_iters, polished, cap_last_drop).
    """

    def __init__(self, depth, eta, X, Y, steps=CKPT_SET):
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
        lam, _ = top_eig(hessian(Ws, X, Y, A_k, dims))
        self.row("lam_max", *_mm(lam))
        self.row("ratio", *_mm(lam * self.eta / 2))
        if self.depth == "1H":
            A_star = closed_form_1h(Ws, X, Y)
            E_star, _ = energy_grad(Ws, X, Y, A_star, dims)
            self.row("gap", *_mm(E_k - E_star))
            self.row("dist", *_mm((A_k - A_star).norm(dim=-1)))
            (W1, b1), (W2, _) = Ws
            w2 = float((W2 ** 2).sum())
            self.row("W2_sq", w2)
            self.row("balance", float((W1 ** 2).sum() + (b1 ** 2).sum()) - w2)
        else:
            M = A_k.shape[0]
            A0 = torch.cat([A_k, forward_state(Ws, X)])
            XX, YY = torch.cat([X, X]), torch.cat([Y, Y])
            A_s, E_s, _, it, stat, n_pol, drop = descend(Ws, XX, YY, A0, dims)
            on_kink = kink_margin(Ws, A_s, dims) < 1e-8
            Ea, Ef = E_s[:M], E_s[M:]
            self.row("gap_Ak", *_mm(E_k - Ea))
            self.row("gap_fwd", *_mm(E_k - Ef))
            self.row("dist_Ak", *_mm((A_k - A_s[:M]).norm(dim=-1)))
            self.row("dist_fwd", *_mm((A_k - A_s[M:]).norm(dim=-1)))
            dE = (Ea - Ef).abs()
            self.row("starts_dE", *_mm(dE))
            self.row("starts_agree", float((dE <= 1e-9 + 1e-6 * Ea.abs()).double().mean()))
            self.row("starts_dA", *_mm((A_s[:M] - A_s[M:]).norm(dim=-1)))
            # counts over the 2M pattern-solves (both starts)
            self.row("stalled", float((stat == 1).sum()))
            self.row("stalled_on_kink", float(((stat == 1) & on_kink).sum()))
            self.row("unconverged", float((stat == 2).sum()))
            self.row("solve_iters", float(it))
            self.row("polished", float(n_pol))
            capped = stat == 2
            self.row("cap_last_drop", float(drop[capped].max()) if capped.any() else 0.0)


class NormProbe(Probe):
    """A `before_map_step` hook logging `layer_norms` at the checkpoints and at k = 10000."""

    def __init__(self, depth, eta, X, Y, steps=NORM_STEPS):
        super().__init__(depth, eta, X, Y, steps)

    def checkpoint(self, A_k):
        for metric, v in layer_norms(self.sheaf).items():
            self.row(metric, v)


# ----------------------------------------------------------------- joint-diffusion runs

def joint_run(arch, method, seed, *, map_optimizer=None, map_hparams=None,
              update="sequential", hook=None, steps=STEPS, every=EVERY):
    """One regression run at the shipped cell of `method`, as the sweep runs it, returning
    the sweep's record fields. `map_optimizer` / `map_hparams` replace the method's map
    optimizer (same rates), `update` and `hook` reach train_joint."""
    from sheaf.network import train_curve
    dims, dt = P.ARCS[ARC]["archs"][arch]
    stalk, map_lr = P.absolute_rates(dt, *P.SHIPPED[ARC][arch][method])
    train_test, _ = A.data(ARC)
    M = train_test[0].shape[0]
    t0 = time.perf_counter()
    _, hist = train_curve(dims, steps, train_test, hidden_optimizer="gd",
                          hidden_lr=stalk * M, map_optimizer=map_optimizer or method,
                          map_lr=map_lr,
                          map_hparams=P.MAP_HPARAMS[method] if map_hparams is None
                          else map_hparams,
                          seed=seed, every=every, update=update, before_map_step=hook)
    rec = {"status": A._status(hist, ("train", "test")), "step": hist["step"],
           "train": A._r6(hist["train"][-1]), "test": A._r6(hist["test"][-1]),
           **A._curves(hist, ("train", "test")),
           "baseline": A._r6(float(train_test[1].var(unbiased=False).item())),
           "seconds": A._r6(time.perf_counter() - t0)}
    rec["score"] = rec["test"]
    return rec


def sweep_key(arch, method, seed):
    """The sweep's key of the shipped run of `method` (the variant runs reuse its cell)."""
    cell = P.SHIPPED[ARC][arch]["adam" if method == "adam_nobc" else method]
    return A.key(A.job(ARC, arch, method, *cell, seed))


def variant_key(j):
    exp, arch, method, seed = j
    return f"{exp}|v1|{sweep_key(arch, method, seed)}"


def variant_job(j):
    """Worker: E1 = Adam on the maps without bias correction ("adam_nobc", the shipped Adam
    cell and constants); E2 = the simultaneous update at a shipped cell."""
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


def probe_job(j, probe_cls=Probe, steps=None, key=gap_key):
    """Worker: one shipped run under a probe. Returns the record with the probe's rows."""
    arch, method, seed = j
    train_test, _ = A.data(ARC)
    kw = {} if steps is None else {"steps": steps}
    probe = probe_cls(arch, eta_A(arch, method), train_test[0], train_test[1], **kw)
    rec = joint_run(arch, method, seed, hook=probe)
    return {"key": key(j), "depth": arch, "optimizer": method, "seed": seed,
            "eta_A": eta_A(arch, method), "status": rec["status"], "train": rec["train"],
            "test": rec["test"], "seconds": rec["seconds"], "rows": probe.rows}


def norms_job(j):
    return probe_job(j, NormProbe, key=norms_key)


# --------------------------------------------------------------- the relaxed 1H arm

DIMS1, DT1 = P.ARCS[ARC]["archs"]["1H"]
DIMS2, DT2 = P.ARCS[ARC]["archs"]["2H"]
MULTS = (0.1, 1 / 3, 1.0, 3.0, 10.0)
MAX_EXTEND = 3
CAPTURE = (NORM_WINDOW_START, STEPS)        # steps whose maps and unit states are kept


def shipped_lr(arch, method):
    dims, dt = P.ARCS[ARC]["archs"][arch]
    return P.absolute_rates(dt, *P.SHIPPED[ARC][arch][method])[1]


def relaxed_curve(method, map_lr, seed, steps=STEPS, every=EVERY, on_ckpt=None):
    """Train [2,30,1] by relaxed activations; (sheaf, hist) shaped like
    network.train_curve's, plus `norms` = [step, metric, value] rows at NORM_STEPS
    (theta_{k-1}, the maps the k-th map step differentiates)."""
    from sheaf.dynamics import make_optimizer
    from sheaf.network import feedforward_sheaf, forward, mse, supervised_state
    (Xa, Ya, Xb, Yb), _ = A.data(ARC)
    torch.manual_seed(seed)
    sh = feedforward_sheaf(DIMS1)
    params = [p for p in sh.parameters() if p.requires_grad]
    opt = make_optimizer(params, method, map_lr, weight_decay=0.0, **P.MAP_HPARAMS[method])
    hist = {"step": [], "train": [], "test": []}
    norms = []

    def sample(k):
        if k % every and k != steps:
            return
        with torch.no_grad():
            hist["step"].append(k)
            hist["train"].append(mse(forward(sh, Xa), Ya).item())
            hist["test"].append(mse(forward(sh, Xb), Yb).item())

    sample(0)
    for k in range(1, steps + 1):
        with torch.no_grad():
            a = closed_form_1h(maps(sh), Xa, Ya)
            if k in NORM_STEPS:
                norms += [[k, m, v] for m, v in layer_norms(sh).items()]
                if on_ckpt is not None:
                    on_ckpt(k, sh)
        opt.zero_grad()
        loss = sh.energy(supervised_state(sh, Xa, Ya, hidden=[a])).mean()
        loss.backward()
        opt.step()
        sample(k)
        if not math.isfinite(hist["train"][-1]) or not math.isfinite(loss.item()):
            hist["train"].append(float("nan"))      # make the failure visible to _status
            break
    hist["norms"] = norms
    return sh, hist


def relaxed1_key(j):
    method, mult, seed = j
    return f"relaxed|v1|1H|{method}|{mult:.6g}|{seed}|{STEPS}|{EVERY}"


def _capture_1h(maps_, units, Xa, Xb):
    """on_ckpt for the 1H report runs: the maps and each hidden unit's |v_i| = |W2[i]| and
    whether it is dead (pre-activation <= 0 on every training / test input)."""
    def on(k, sh):
        if k not in CAPTURE:
            return
        l1, l2 = sh.source_maps[0].layers[0], sh.source_maps[1].layers[0]
        W1, b1, W2 = l1.weight, l1.bias, l2.weight
        maps_[str(k)] = {"W1": W1.tolist(), "b1": b1.tolist(), "W2": W2[0].tolist(),
                         "b2": float(l2.bias[0])}
        units.append([k, {"v": W2[0].abs().tolist(),
                          "dead": ((Xa @ W1.T + b1) <= 0).all(0).tolist(),
                          "dead_test": ((Xb @ W1.T + b1) <= 0).all(0).tolist()}])
    return on


def relaxed1_job(j, *, capture=False):
    """Worker: one relaxed 1H run at `mult` x the shipped map rate. With `capture`, the
    record also holds the maps and unit states at k = 10000 and 20000."""
    method, mult, seed = j
    lr = mult * shipped_lr("1H", method)
    (Xa, Ya, Xb, _), _ = A.data(ARC)
    maps_, units = {}, []
    t0 = time.perf_counter()
    _, hist = relaxed_curve(method, lr, seed,
                            on_ckpt=_capture_1h(maps_, units, Xa, Xb) if capture else None)
    rec = {"key": relaxed1_key(j), "arch": "1H", "optimizer": method, "mult": mult,
           "map_lr": lr, "seed": seed, "status": A._status(hist, ("train", "test")),
           "step": hist["step"], "train": A._r6(hist["train"][-1]),
           "test": A._r6(hist["test"][-1]), **A._curves(hist, ("train", "test")),
           "baseline": A._r6(float(Ya.var(unbiased=False).item())),
           "norms": hist["norms"], "seconds": A._r6(time.perf_counter() - t0)}
    rec["score"] = rec["test"]
    if capture:
        rec["maps"], rec["units"] = maps_, units
    return rec


def relaxed1_report_job(j):
    return relaxed1_job(j, capture=True)


def lagnorms_key(j):
    method, seed = j
    return f"lagnorms|v1|{method}|{seed}"


def lagnorms_job(j):
    """Worker: one shipped 1H run under NormProbe (the norms of the lagged arm)."""
    method, seed = j
    rec = probe_job(("1H", method, seed), NormProbe, key=lambda _: lagnorms_key(j))
    return {**rec, "norms": rec.pop("rows")}


# --------------------------------------------------------------- the relaxed 2H arm

def unit_stats_2h(sh, Xtr, Xte):
    """Output-layer units (the second hidden layer): u_i = (W2[i,:], b2[i]), v_i = W3[i];
    dead = its ReLU outputs 0 along the forward pass on every train (test) input."""
    (W1, b1), (W2, b2), (W3, _) = maps(sh)

    def dead(X):
        h1 = torch.relu(X @ W1.T + b1)
        return ((h1 @ W2.T + b2) <= 0).all(dim=0)
    return {"u": torch.cat([W2, b2[:, None]], 1).norm(dim=1).tolist(),
            "v": W3[0].abs().tolist(), "dead": dead(Xtr).tolist(), "dead_test": dead(Xte).tolist()}


def relaxed2_curve(method, map_lr, seed, steps=STEPS, every=EVERY):
    """Train [2,10,8,1] by relaxed activations (`exact_solve` before every map step);
    hist also holds `norms` and `units` at NORM_STEPS and the solver's statistics."""
    from sheaf.dynamics import make_optimizer
    from sheaf.network import feedforward_sheaf, forward, mse, supervised_state
    (Xa, Ya, Xb, Yb), _ = A.data(ARC)
    torch.manual_seed(seed)
    sh = feedforward_sheaf(DIMS2)
    params = [p for p in sh.parameters() if p.requires_grad]
    opt = make_optimizer(params, method, map_lr, weight_decay=0.0, **P.MAP_HPARAMS[method])
    hist = {"step": [], "train": [], "test": []}
    norms, units = [], []
    it_hist = np.zeros(MAX_NEWTON + 2, dtype=np.int64)
    n_kink = n_solves = n_fallback = 0
    Aprev = None

    def sample(k):
        if k % every and k != steps:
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
            if k in NORM_STEPS:
                norms += [[k, m, v] for m, v in layer_norms(sh).items()]
                units.append([k, unit_stats_2h(sh, Xa, Xb)])
        if not bool(torch.isfinite(Astar).all()):
            hist["train"].append(float("nan"))
            break
        opt.zero_grad()
        loss = sh.energy(supervised_state(sh, Xa, Ya, hidden=list(torch.split(Astar, HD, -1)))).mean()
        loss.backward()
        opt.step()
        Aprev = Astar
        sample(k)
        if not np.isfinite(hist["train"][-1]):
            break
    cum = np.cumsum(it_hist)
    median_it = int(np.searchsorted(cum, cum[-1] / 2)) if cum[-1] else None
    hist.update(norms=norms, units=units,
                solve={"median_iters": median_it, "mean_iters": float((it_hist * np.arange(len(it_hist))).sum() / max(cum[-1], 1)),
                       "kink_share": n_kink / max(n_solves, 1), "fallback": n_fallback,
                       "solves": n_solves})
    return sh, hist


def relaxed2_key(j):
    method, mult, seed = j[:3]
    return f"relaxed2h|v1|{method}|{mult:.6g}|{seed}|{STEPS}|{EVERY}"


def relaxed2_job(j, steps=STEPS):
    """Worker: one relaxed 2H run at `mult` x the shipped map rate."""
    method, mult, seed = j
    lr = mult * shipped_lr("2H", method)
    (_, Ya, _, _), _ = A.data(ARC)
    t0 = time.perf_counter()
    _, hist = relaxed2_curve(method, lr, seed, steps=steps)
    rec = {"key": relaxed2_key(j), "arch": "2H", "optimizer": method, "mult": mult,
           "map_lr": lr, "seed": seed, "status": A._status(hist, ("train", "test")),
           "step": hist["step"], "train": A._r6(hist["train"][-1]),
           "test": A._r6(hist["test"][-1]), **A._curves(hist, ("train", "test")),
           "baseline": A._r6(float(Ya.var(unbiased=False).item())),
           "norms": hist["norms"], "units": hist["units"], "solve": hist["solve"],
           "seconds": A._r6(time.perf_counter() - t0)}
    rec["score"] = rec["test"]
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
    """{mult: median or None} -- None when any run on those seeds is unusable."""
    out = {}
    for g in grid_:
        vals, bad = H.cell(have, [(method, g, s) for s in seeds], key=key, field="score",
                           reject=A.collapsed)
        out[g] = None if bad or len(vals) < len(seeds) else H.median(vals)
    return out


def tune(run, key, methods=P.METHODS):
    """The relaxed arm's map rate, per method, by the sweep's protocol.

    The grid {1/10, 1/3, 1, 3, 10} x the shipped map rate runs on rank seed 100; the best
    LADDER cells with no unusable run go on to all of 100-104 and are ordered by median;
    every cell of that ladder runs on screen seeds 400-429 and is rejected on ANY unusable
    run (non-finite, diverged, or collapsed = final train MSE >= Var(Y)); the best screen
    median wins, subject to every run on seeds 42-44 being usable. A pick at an edge of its
    grid extends the grid one half-decade in that direction and the selection reruns
    (records are reused), up to MAX_EXTEND times.

    `run(jobs, label)` returns the records keyed by `key` -- it runs whatever is missing,
    or, to replay the selection from stored records, only looks them up.
    """
    rank, screen, health = BANDS["rank"], BANDS["screen"], P.HEALTH_SEEDS
    state = {m: {"n_lo": 0, "n_hi": 0, "done": False} for m in methods}
    picks = {}
    for _ in range(MAX_EXTEND + 1):
        todo = [m for m in methods if not state[m]["done"]]
        if not todo:
            break
        grids = {m: grid(state[m]["n_lo"], state[m]["n_hi"]) for m in todo}
        have = run([(m, g, rank[0]) for m in todo for g in grids[m]], "rank grid")
        ladders = {m: P.ladder(_cells(have, key, m, grids[m], rank[:1]), keep=P.LADDER)
                   for m in todo}
        have = run([(m, g, s) for m in todo for g in ladders[m] for s in rank[1:]],
                   "rank runoff")
        ladders = {m: P.ladder(_cells(have, key, m, ladders[m], rank), keep=P.LADDER)
                   for m in todo}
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
