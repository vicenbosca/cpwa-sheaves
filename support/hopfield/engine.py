"""The batched retrieval engine: the central-unit sheaf's flow with explicit gradients.

`sheaf.hopfield` builds the central unit as a CellularSheaf and retrieves through
`sheaf.infer`. This module runs the SAME flow on a batch of cues with the gradient written
out, which is what makes the held-out sweeps affordable; tests/test_engine.py checks the two
agree (identical read-outs, states to rounding).

State: pixels x (B, n) and the hub value h = s z (B, P); the stored code of pattern k
is h = s b_k. A memory is the library X (P, n), a linear decoder (the hub map's first
coordinate is h / s @ A, A = X for the central unit), anchors on the hub, and the
constants gamma (pixel map gain, 1 in the paper), lam and s. Gradients reproduce the
library's: a ReLU mask is 0 at an exact kink and sign(0) = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

DT = torch.float64


# ---------------------------------------------------------------------------- decoders

class LinearDecoder:
    """yhat(w) = A^T w, A (d, n); `codes` (P, d) holds the stored codes in w = z/s units."""

    kind = "linear"

    def __init__(self, A, codes):
        self.A = A.to(DT)
        self.codes = codes.to(DT)
        self.d = self.A.shape[0]
        self.offset = None

    def __call__(self, w):
        return w @ self.A


def onehot_decoder(X):
    """The central unit: A = X, stored codes the basis vectors, d = P."""
    X = X.to(DT)
    return LinearDecoder(X, torch.eye(X.shape[0], dtype=DT))


# ----------------------------------------------------------------------------- anchors

@dataclass
class Anchor:
    """One anchor edge from the hub to a pinned zero. `weight` is the weight applied to
    the hub value h, `cap` (capped) is in h units."""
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


def anchor_energy(a, z, s):
    w = a.weight
    if a.kind == "capped":
        return w * torch.clamp(z.abs(), max=a.cap).sum(-1)
    if a.kind == "wall":
        return w / (2 * s ** 2) * (torch.relu(-z) ** 2).sum(-1)
    raise ValueError(a.kind)


def anchor_grad(a, z, s):
    """The gradient the library's maps and potentials give, ReLU masks and sign(0) = 0
    included."""
    w = a.weight
    if a.kind == "capped":
        return w * torch.sign(z) * (z.abs() <= a.cap)
    if a.kind == "wall":
        return w / s ** 2 * torch.clamp(z, max=0)
    raise ValueError(a.kind)


# ---------------------------------------------------------------------------- memories

@dataclass
class Memory:
    """A library X (P, n), a decoder, its anchors and the constants."""
    X: torch.Tensor
    decoder: object
    anchors: tuple = ()
    gamma: float = 1.0
    lam: float = 0.05
    s: float = 6.0

    @property
    def P(self):
        return self.X.shape[0]

    @property
    def n(self):
        return self.X.shape[1]

    @property
    def d(self):
        return self.decoder.d

    @property
    def codes(self):
        """Stored codes in h units, (P, d)."""
        return self.s * self.decoder.codes


def central(X, *, lam=0.05, omega=1.5, cap=0.35, zeta=10.0, s=6.0):
    """The central-unit sheaf of X in the engine's terms (the constants of the paper)."""
    X = X.to(DT)
    return Memory(X, onehot_decoder(X), (capped(omega / s, cap * s), wall(zeta)),
                  gamma=1.0, lam=lam, s=s)


def _signed(x):
    """x itself, through the pixel map's relu(t) - relu(-t): the library's gradient of
    the data channel vanishes at exactly t = 0, and so does this one."""
    return torch.relu(x) - torch.relu(-x)


def base_energy(mem, x, z):
    """The pixel-hub edges alone (no anchors), per state (B,)."""
    g, lam = mem.gamma, mem.lam
    data = 0.5 * g ** 2 * ((_signed(x) - mem.decoder(z / mem.s)) ** 2).sum(-1)
    return data + 0.5 * lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)


def energy(mem, x, z):
    """The whole energy, per state (B,). A memory with its own `energy` supplies it."""
    if hasattr(mem, "energy"):
        return mem.energy(x, z)
    return base_energy(mem, x, z) + sum(anchor_energy(a, z, mem.s) for a in mem.anchors)


def grads(mem, x, z, *, need_x=True):
    """(dV/dx or None, dV/dz). A memory with its own `grads` supplies them."""
    if hasattr(mem, "grads"):
        return mem.grads(x, z, need_x=need_x)
    g2, s = mem.gamma ** 2, mem.s
    r = x - (z / s) @ mem.decoder.A
    gz = -(g2 / s) * (r @ mem.decoder.A.T)
    for a in mem.anchors:
        gz = gz + anchor_grad(a, z, s)
    if not need_x:
        return None, gz
    gx = g2 * r * (x != 0).to(DT) + mem.lam ** 2 * (x.abs() - 1) * torch.sign(x)
    return gx, gz


# --------------------------------------------------------------------------- retrieval

def phase(mem, x, z, *, free_x, optimizer, lr, steps, momentum=0.9):
    """`steps` of torch.optim.SGD's update (plain gd or heavy-ball momentum) on the hub,
    and on the pixels too when free_x. lr is the step on the pixels and on h = s z."""
    if optimizer not in ("gd", "momentum"):
        raise ValueError(f"the engine runs gd or momentum, not {optimizer!r}")
    bx = bz = None
    for _ in range(steps):
        gx, gz = grads(mem, x, z, need_x=free_x)
        if optimizer == "momentum":
            bz = gz.clone() if bz is None else momentum * bz + gz
            gz = bz
            if free_x:
                bx = gx.clone() if bx is None else momentum * bx + gx
                gx = bx
        z = z - lr * gz
        if free_x:
            x = x - lr * gx
    return x, z


def read(x):
    """The sign read-out, with an exact 0 read as +1."""
    return torch.where(x >= 0, 1.0, -1.0).to(DT)


HEAT = dict(optimizer="gd", lr=0.02, steps=2000)


@dataclass
class Retrieval:
    bits: torch.Tensor          # (B, n) sign read-out
    x: torch.Tensor             # (B, n) final pixels
    z: torch.Tensor             # (B, d) final hub value h = s z
    z1: torch.Tensor            # (B, d) hub value at the end of phase 1


def retrieve(mem, cues, *, phase1=HEAT, phase2=HEAT):
    """The two-phase protocol from (cue, 0): phase 1 moves the hub with the pixels pinned,
    phase 2 moves pixels and hub together."""
    x = cues.to(DT).clone()
    z = torch.zeros(x.shape[0], mem.d, dtype=DT)
    with torch.no_grad():
        x, z = phase(mem, x, z, free_x=False, **phase1)
        z1 = z.clone()
        x, z = phase(mem, x, z, free_x=True, **phase2)
    return Retrieval(read(x), x, z, z1)


def continue_flow(mem, x, z, *, lr, steps):
    """More phase-2 gd from (x, z)."""
    with torch.no_grad():
        return phase(mem, x, z, free_x=True, optimizer="gd", lr=lr, steps=steps)
