"""Edge costs. An edge e = (u, v) compares the reports z_u = F_u(x_u) and z_v = F_v(x_v).

An EdgePotential prices the coboundary z_v - z_u alone (squared, L1). An EdgeLoss may read
the two reports separately (CrossEntropyLoss). Reports have shape (..., d_e); `energy`
sums over the last axis, and every `grad` has the shape of the report it is taken in.
"""

from __future__ import annotations

import torch


class EdgePotential:
    """phi(z) of the coboundary z = z_v - z_u: `energy(z)` and its gradient `grad(z)`."""

    def energy(self, z):
        raise NotImplementedError

    def grad(self, z):
        raise NotImplementedError


class SquaredPotential(EdgePotential):
    """phi(z) = 1/2 ||z||^2, whose energy is the Dirichlet energy."""

    def energy(self, z):
        return 0.5 * (z ** 2).sum(dim=-1)

    def grad(self, z):
        return z


class L1Potential(EdgePotential):
    """phi(z) = ||z||_1, with gradient sign(z) (sign(0) = 0)."""

    def energy(self, z):
        return z.abs().sum(dim=-1)

    def grad(self, z):
        return z.sign()


class EdgeLoss:
    """l(z_u, z_v): `energy(zu, zv)` and its partial gradients `grad_u`, `grad_v`."""

    def energy(self, zu, zv):
        raise NotImplementedError

    def grad_u(self, zu, zv):
        raise NotImplementedError

    def grad_v(self, zu, zv):
        raise NotImplementedError


class DiscrepancyLoss(EdgeLoss):
    """A potential as an edge loss: l(z_u, z_v) = phi(z_v - z_u)."""

    def __init__(self, potential):
        self.potential = potential

    def energy(self, zu, zv):
        return self.potential.energy(zv - zu)

    def grad_u(self, zu, zv):
        return -self.potential.grad(zv - zu)

    def grad_v(self, zu, zv):
        return self.potential.grad(zv - zu)


class CrossEntropyLoss(EdgeLoss):
    """Cross-entropy of a label z_v (the edge's target, pinned) against scores z_u:

        "softmax"   l = -sum_i z_v,i log softmax(z_u)_i
        "sigmoid"   l = -sum_i [z_v,i log sigmoid(z_u,i) + (1 - z_v,i) log sigmoid(-z_u,i)]
    """

    def __init__(self, activation="softmax"):
        if activation not in ("softmax", "sigmoid"):
            raise ValueError(f"activation is 'softmax' or 'sigmoid', got {activation!r}")
        self.activation = activation

    def _log_probs(self, zu):
        """log phi(z_u), and for "sigmoid" also log(1 - phi(z_u))."""
        if self.activation == "softmax":
            return torch.log_softmax(zu, dim=-1), None
        return torch.nn.functional.logsigmoid(zu), torch.nn.functional.logsigmoid(-zu)

    def energy(self, zu, zv):
        log_p, log_1mp = self._log_probs(zu)
        if log_1mp is None:
            return -(zv * log_p).sum(dim=-1)
        return -(zv * log_p + (1.0 - zv) * log_1mp).sum(dim=-1)

    def grad_u(self, zu, zv):
        if self.activation == "softmax":
            return torch.softmax(zu, dim=-1) * zv.sum(dim=-1, keepdim=True) - zv
        return torch.sigmoid(zu) - zv

    def grad_v(self, zu, zv):
        log_p, log_1mp = self._log_probs(zu)
        if log_1mp is None:
            return -log_p
        return -(log_p - log_1mp)


SQUARED = SquaredPotential()


def as_edge_loss(cost):
    """An EdgeLoss unchanged; an EdgePotential wrapped in a DiscrepancyLoss."""
    if isinstance(cost, EdgeLoss):
        return cost
    if isinstance(cost, EdgePotential):
        return DiscrepancyLoss(cost)
    raise TypeError(f"expected an EdgePotential or an EdgeLoss, got {type(cost).__name__}")
