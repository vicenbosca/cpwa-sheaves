"""Edge costs for the sheaf energy.

An edge compares the two "reports" its endpoints send into it,

    z_u = F_{u<=e}(x_u),   z_v = F_{v<=e}(x_v),

each a vector of length k (k = the edge's stalk dimension d_e). The sheaf energy
is the sum of one such edge cost over all edges. Costs come in two flavours.

  EdgePotential -- a cost of the DISAGREEMENT between the two reports alone,
      z = z_v - z_u (the coboundary (delta x)_e = target - source). The energy is
          E(x) = sum over edges of phi(z_v - z_u),
      whose gradient is the sheaf Laplacian delta^T grad(phi). Squared and L1
      are of this kind; Zero switches an edge off.

  EdgeLoss -- the more general cost l(z_u, z_v), allowed to read the two reports
      separately and not only through their difference. Every EdgePotential is
      the special case l(z_u, z_v) = phi(z_u - z_v); DiscrepancyLoss writes it in
      this form so the sheaf can use one code path. Two costs here genuinely need
      both reports: CrossEntropyLoss, which reads the source as scores and the
      target as the pinned label they should have produced, and
      ActivatedSquaredLoss, which squashes the source through an activation before
      charging squared error (see their docstrings). They are the training and
      prediction halves of one output edge -- same activation, different price.

Shapes and conventions:
  * A report tensor has shape (..., k): any number of leading (batch/edge) axes,
    then the length-k stalk axis last.
  * energy() returns one number per edge -- it sums the per-coordinate costs
    along the last axis, so shape (..., k) collapses to (...).
  * grad()/grad_u()/grad_v() return a gradient with the SAME shape as the report
    they are taken with respect to.
  * Every operation is plain differentiable torch, so autograd can differentiate
    energy() directly. The explicit grad methods return that same gradient
    without autograd, for the hand-rolled ("euler") integration path.
"""

from __future__ import annotations

import torch


# --------------------------------------------------------------------------
# Disagreement potentials phi(z),  z = z_u - z_v
# --------------------------------------------------------------------------

class EdgePotential:
    """Base class for costs of the disagreement z = z_u - z_v.

    A subclass defines the cost phi(z) in energy() and its gradient in grad().

    `degree` records positive homogeneity: phi(s z) = s^degree phi(z) for s > 0,
    or None when no such exponent exists. It is what lets a caller scale a
    restriction map so the edge carries a PRESCRIBED weight w -- scaling the map
    by w^(1/degree) multiplies the edge's energy by exactly w. A non-homogeneous
    potential has no such scale, since changing the scale also moves the
    potential's own shape.
    """

    degree = None

    def energy(self, z):
        """phi(z): one number per edge, summing the per-coordinate cost along the
        last (length-k stalk) axis, (..., k) -> (...)."""
        raise NotImplementedError

    def grad(self, z):
        """Gradient of phi at z, same shape as z."""
        raise NotImplementedError


class SquaredPotential(EdgePotential):
    """phi(z) = 1/2 ||z||^2 -- the squared-error (Dirichlet) cost. grad = z.

    The factor 1/2 is what makes the second derivative of the linearized energy
    exactly the sheaf Laplacian L rather than 2L. Because the pull grows with the
    disagreement, a single badly violated edge dominates the descent.
    """

    degree = 2

    def energy(self, z):
        return 0.5 * (z ** 2).sum(dim=-1)

    def grad(self, z):
        return z


class L1Potential(EdgePotential):
    """phi(z) = ||z||_1 = sum_i |z_i|.

    Penalizes every nonzero disagreement by the same amount regardless of size,
    so it is robust to outliers. grad = sign(z), taking sign(0) = 0.
    """

    degree = 1

    def energy(self, z):
        return z.abs().sum(dim=-1)

    def grad(self, z):
        return z.sign()


    # not homogeneous: delta fixes an absolute scale, so degree stays None


class ZeroPotential(EdgePotential):
    """phi(z) = 0 -- an edge that costs nothing. grad = 0.

    How you take edges OUT of an energy while leaving the sheaf intact: with
    per-edge costs, this restricts the energy and its gradient to the rest.
    """

    degree = 1      # phi(s z) = 0 = s^d phi(z) for every d; 1 is as good as any

    def energy(self, z):
        return (z * 0.0).sum(dim=-1)      # via z, so autograd still reaches the inputs

    def grad(self, z):
        return torch.zeros_like(z)


# --------------------------------------------------------------------------
# General edge losses l(z_u, z_v)  (may use both reports, not just z_u - z_v)
# --------------------------------------------------------------------------

class EdgeLoss:
    """Base class for edge costs that may read the two reports separately.

    A subclass defines the cost l(z_u, z_v) in energy() and its two partial
    gradients in grad_u() and grad_v().
    """

    def energy(self, zu, zv):
        """l(z_u, z_v): one number per edge, summing along the last (stalk) axis,
        (..., k) -> (...)."""
        raise NotImplementedError

    def grad_u(self, zu, zv):
        """Partial gradient d l / d z_u, same shape as z_u."""
        raise NotImplementedError

    def grad_v(self, zu, zv):
        """Partial gradient d l / d z_v, same shape as z_v."""
        raise NotImplementedError


class DiscrepancyLoss(EdgeLoss):
    """Adapts a disagreement potential phi into the two-report interface.

    Sets l(z_u, z_v) = phi(z_v - z_u), the potential of the coboundary
    (delta x)_e = z_v - z_u = target - source, so an EdgePotential can be used
    wherever an EdgeLoss is expected and the sheaf has a single code path. The
    partial gradient w.r.t. the source report z_u is -grad phi; w.r.t. the target
    report z_v it is +grad phi.
    """

    def __init__(self, potential):
        if not isinstance(potential, EdgePotential):
            raise TypeError(
                f"DiscrepancyLoss expects an EdgePotential, got {type(potential).__name__}")
        self.potential = potential

    def energy(self, zu, zv):
        return self.potential.energy(zv - zu)

    def grad_u(self, zu, zv):
        return -self.potential.grad(zv - zu)

    def grad_v(self, zu, zv):
        return self.potential.grad(zv - zu)


class CrossEntropyLoss(EdgeLoss):
    """The cost of an OUTPUT edge: logits on the source, a pinned label on the target.

        l(z_u, z_v) = -sum_i (z_v)_i log phi(z_u)_i          (activation "softmax")
                    = -sum_i (z_v)_i log sigmoid((z_u)_i)
                      + (1 - (z_v)_i) log sigmoid(-(z_u)_i)  (activation "sigmoid")

    The source report z_u is read as unnormalized scores, squashed by phi into a
    distribution; the target report z_v is read as the observed one -- a one-hot
    row for "softmax", independent 0/1 coordinates for "sigmoid". The partial
    gradient in the source collapses to the discrepancy,

        d l / d z_u = phi(z_u) - z_v,

    the activation's Jacobian cancelling against the log: the same local update an
    ordinary squared edge performs, at no extra cost. (For "softmax" that form
    assumes the label is normalized, sum_i (z_v)_i = 1, as a one-hot row is; the
    gradient implemented below carries the general factor sum_i (z_v)_i so that it
    matches autograd for any target whatever, and reduces to phi(z_u) - z_v on a
    normalized one. For "sigmoid" the coordinates are independent and the form is
    exact as written.) The partial in the target is -log phi(z_u), which for
    "sigmoid" is just -z_u.

    Two ways this differs from every other cost here, both consequences of one
    report being data:

      * ORIENTATION MATTERS. z_u and z_v are not interchangeable -- swapping them
        gives a different (and meaningless) cost. Put the logits at the edge's
        SOURCE and the label at its TARGET.
      * IT IS NOT AN AGREEMENT COST. There is no finite pair of reports where it
        vanishes: driving it to zero drives ||z_u|| to infinity. So it does not
        belong on an edge between two free vertices, where descent would simply
        inflate the logits; it belongs on an edge whose target is pinned data and
        whose source is the last learnable map.
    """

    _ACTIVATIONS = ("softmax", "sigmoid")

    def __init__(self, activation="softmax"):
        if activation not in self._ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(self._ACTIVATIONS)}, "
                             f"got {activation!r}")
        self.activation = activation

    def _log_probs(self, zu):
        """log phi(z_u), computed stably. For "sigmoid", also the complement's log."""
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
            # phi(z_u) sum_i (z_v)_i - z_v; the sum is 1 for a one-hot label
            return torch.softmax(zu, dim=-1) * zv.sum(dim=-1, keepdim=True) - zv
        return torch.sigmoid(zu) - zv

    def grad_v(self, zu, zv):
        log_p, log_1mp = self._log_probs(zu)
        if log_1mp is None:
            return -log_p
        return -(log_p - log_1mp)          # = -z_u, since log s(z) - log s(-z) = z


class ActivatedSquaredLoss(EdgeLoss):
    """Squared error charged AFTER squashing the source through an activation.

        l(z_u, z_v) = 1/2 ||phi(z_u) - z_v||^2

    What it is for: a network whose last layer ends in an activation. That activation
    CAN be a restriction map -- RestrictionMap takes activation="sigmoid", and the
    local adjoint (its Jacobian) carries it once it leaves CPWA -- and charging this
    cost on an affine map is exactly charging squared error on that map instead:
    1/2 ||F(x) - z_v||^2 for F = phi o (affine). Same energy, same gradient.

    The reason to move it here anyway is the OTHER cost on the same edge. Training
    prices this edge with CrossEntropyLoss, which needs the pre-activation scores to
    stay numerically stable; if phi were inside the map, the edge's source report would
    be the probability and cross-entropy would have to read it in the saturating
    domain. Keeping the map affine lets both regimes read the same logits.

    The gradient in the source carries the activation's Jacobian,

        d l / d z_u = J_phi(z_u)^T (phi(z_u) - z_v),

    which is the best linear approximation to phi's adjoint at the current operating
    point; in the target it is the plain discrepancy z_v - phi(z_u).

    Unlike CrossEntropyLoss this IS an agreement cost: it vanishes at z_v = phi(z_u),
    a finite and attainable pair, which is what lets it carry a RELAXATION. The two are
    the halves of one output edge -- cross-entropy prices it while the target is pinned
    to a label and the maps are learning, this prices it while the target is free and
    the answer is being read off. Under this cost the relaxed target settles at
    phi(source), so the output stalk holds what the network actually outputs rather than
    the pre-activation scores.
    """

    _ACTIVATIONS = ("softmax", "sigmoid")

    def __init__(self, activation="softmax"):
        if activation not in self._ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(self._ACTIVATIONS)}, "
                             f"got {activation!r}")
        self.activation = activation

    def _phi(self, zu):
        if self.activation == "softmax":
            return torch.softmax(zu, dim=-1)
        return torch.sigmoid(zu)

    def energy(self, zu, zv):
        return 0.5 * ((self._phi(zu) - zv) ** 2).sum(dim=-1)

    def grad_u(self, zu, zv):
        p = self._phi(zu)
        d = p - zv
        if self.activation == "softmax":
            # J = diag(p) - p p^T is symmetric, so J^T d = p * (d - <p, d>)
            return p * (d - (p * d).sum(dim=-1, keepdim=True))
        return p * (1.0 - p) * d           # J is diagonal for sigmoid

    def grad_v(self, zu, zv):
        return zv - self._phi(zu)


# --------------------------------------------------------------------------
# Defaults and helpers
# --------------------------------------------------------------------------

SQUARED = SquaredPotential()


def as_edge_loss(cost):
    """Return `cost` as an EdgeLoss.

    An EdgeLoss is returned unchanged; an EdgePotential is wrapped in a
    DiscrepancyLoss. This lets the sheaf energy take a single code path whatever
    kind of cost it was given.
    """
    if isinstance(cost, EdgeLoss):
        return cost
    if isinstance(cost, EdgePotential):
        return DiscrepancyLoss(cost)
    raise TypeError(f"expected EdgePotential or EdgeLoss, got {type(cost).__name__}")
