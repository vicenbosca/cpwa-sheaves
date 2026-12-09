"""The central-unit sheaf's two-phase retrieval on a batch of cues, with the gradient written out.

`sheaf.hopfield` builds the same sheaf as a CellularSheaf and retrieves through `sheaf.infer`;
tests/test_engine.py checks that the two agree. The state is the pixels x (B, n) and the hub
value h = s z (B, P), so one step size moves both. The gradients are the library's: a ReLU
mask is 0 at an exact kink and sign(0) = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sheaf import hopfield as SH

DT = torch.float64
LR, STEPS = SH.PHASE1["lr"], SH.PHASE1["steps"]      # gd, in each phase
read = SH.read


# ----------------------------------------------------------------------------- anchors

@dataclass
class Anchor:
    """One anchor edge from the hub to a pinned zero. `weight` multiplies the hub value h,
    `cap` (capped) is in h units."""
    kind: str
    weight: float
    cap: float = 0.0


def capped(kappa, cap):
    """kappa sum_i min(|h_i|, cap) under L1: omega min(|z|, c) with kappa = omega / s,
    cap = c s."""
    return Anchor("capped", kappa, cap=cap)


def wall(rho):
    """rho / (2 s^2) ||relu(-h)||^2 = rho / 2 ||relu(-z)||^2: rho = zeta."""
    return Anchor("wall", rho)


def anchor_energy(a, h, s):
    w = a.weight
    if a.kind == "capped":
        return w * torch.clamp(h.abs(), max=a.cap).sum(-1)
    if a.kind == "wall":
        return w / (2 * s ** 2) * (torch.relu(-h) ** 2).sum(-1)
    raise ValueError(a.kind)


def anchor_grad(a, h, s):
    w = a.weight
    if a.kind == "capped":
        return w * torch.sign(h) * (h.abs() <= a.cap)
    if a.kind == "wall":
        return w / s ** 2 * torch.clamp(h, max=0)
    raise ValueError(a.kind)


# ---------------------------------------------------------------------------- memories

@dataclass
class Memory:
    """The library X (P, n), the anchors on the hub and the constants."""
    X: torch.Tensor
    anchors: tuple = ()
    lam: float = SH.LAM
    s: float = SH.S

    def __post_init__(self):
        self.X = self.X.to(DT)

    @property
    def P(self):
        return self.X.shape[0]

    @property
    def d(self):
        """The hub's dimension."""
        return self.X.shape[0]


def central(X, *, lam=SH.LAM, omega=SH.OMEGA, cap=SH.CAP, zeta=SH.ZETA, s=SH.S):
    """The central-unit sheaf of X with the paper's constants."""
    return Memory(X, (capped(omega / s, cap * s), wall(zeta)), lam=lam, s=s)


def _signed(x):
    """x itself, through the pixel map's relu(t) - relu(-t): the library's gradient of
    the data channel vanishes at exactly t = 0, and so does this one."""
    return torch.relu(x) - torch.relu(-x)


def energy(mem, x, h):
    """V per state (B,)."""
    data = 0.5 * ((_signed(x) - (h / mem.s) @ mem.X) ** 2).sum(-1)
    base = data + 0.5 * mem.lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
    return base + sum(anchor_energy(a, h, mem.s) for a in mem.anchors)


def grads(mem, x, h, *, need_x=True):
    """(dV/dx or None, dV/dh). A memory with its own `grads` supplies them."""
    if hasattr(mem, "grads"):
        return mem.grads(x, h, need_x=need_x)
    X, s = mem.X, mem.s
    r = x - (h / s) @ X
    gh = -(1 / s) * (r @ X.T)
    for a in mem.anchors:
        gh = gh + anchor_grad(a, h, s)
    if not need_x:
        return None, gh
    gx = r * (x != 0).to(DT) + mem.lam ** 2 * (x.abs() - 1) * torch.sign(x)
    return gx, gh


def step_bounds(mem):
    """(L_code, L_joint): the curvature of the quadratic parts, on the hub alone and on
    everything; gd is stable for lr < 2 / L. The kinks add none, the wall zeta / s^2."""
    X, s = mem.X, mem.s
    lam_max = float(torch.linalg.eigvalsh(X.T @ X).max()) if X.shape[1] < X.shape[0] \
        else float(torch.linalg.eigvalsh(X @ X.T).max())
    extra = 0.0
    for a in mem.anchors:
        if a.kind == "wall":
            extra += a.weight / s ** 2
    code = lam_max / s ** 2 + extra
    return code, 1.0 + mem.lam ** 2 + code


# --------------------------------------------------------------------------- retrieval

def phase(mem, x, h, *, free_x, lr, steps):
    """`steps` gd steps of size lr on the hub, and on the pixels too when free_x."""
    for _ in range(steps):
        gx, gh = grads(mem, x, h, need_x=free_x)
        h = h - lr * gh
        if free_x:
            x = x - lr * gx
    return x, h


@dataclass
class Retrieval:
    bits: torch.Tensor          # (B, n) sign read-out
    x: torch.Tensor             # (B, n) final pixels
    h: torch.Tensor             # (B, d) final hub value h = s z


def retrieve(mem, cues, *, steps=STEPS):
    """The two-phase protocol from (cue, 0): `steps` gd steps on the hub with the pixels
    pinned, then `steps` on pixels and hub together."""
    x = cues.to(DT).clone()
    h = torch.zeros(x.shape[0], mem.d, dtype=DT)
    with torch.no_grad():
        x, h = phase(mem, x, h, free_x=False, lr=LR, steps=steps)
        x, h = phase(mem, x, h, free_x=True, lr=LR, steps=steps)
    return Retrieval(read(x), x, h)


def continue_flow(mem, x, h, *, steps, lr=LR):
    """`steps` more phase-2 gd steps from (x, h)."""
    with torch.no_grad():
        return phase(mem, x, h, free_x=True, lr=lr, steps=steps)
