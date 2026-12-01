"""Restriction maps for cellular sheaves.

A restriction map F: R^{d_v} -> R^{d_e} carries a vertex value (in the
d_v-dimensional vertex stalk) into the d_e-dimensional edge stalk. A learnable
map is a stack of `hidden_dims` ReLU layers followed by an output layer, and
`activation` says what follows that output layer:

    - a single ReLU layer      F(x) = ReLU(Wx + b)      hidden_dims=(), "relu"
    - a single affine layer    F(x) = Wx + b            hidden_dims=(), "linear"
    - a single sigmoid layer   F(x) = sigmoid(Wx + b)   hidden_dims=(), "sigmoid"
    - a deep network           F(x) = W_L ReLU(... ReLU(W_1 x + b_1) ...) + b_L
                                                        hidden_dims=[h1, ...], "linear"
      (with "relu" or "sigmoid" the same stack, squashed at the output)

activation defaults to whichever of these the depth implies -- "relu" for a lone
layer, "linear" once there are hidden layers -- so the first and fourth rows are
what you get without passing it.

"relu" and "linear" keep a map continuous piecewise affine, which is what the
convergence theory for these sheaves is built on. "sigmoid" leaves CPWA: the map
is then smooth rather than piecewise affine, and it is the LOCAL ADJOINT -- the
Jacobian below, the best linear approximation to the map's adjoint at the current
point -- that carries it. Everything here already works through that Jacobian, so
the only thing the output activation changes is which diagonal it contributes:
a {0, 1} mask for ReLU, phi'(z) = phi(z)(1 - phi(z)) for sigmoid.

Plus one non-learnable form:

    - a fixed scaled identity  F(x) = scale * x                   (identity=True)

The affine layer is what an output stage needs: a map whose image is all of the
edge stalk, not just its non-negative orthant. The scaled identity holds no
parameters (so it is intrinsically non-trainable), for prescribed identity
couplings.

Any restriction map can be frozen per incidence (dropped from training) by
setting requires_grad=False on its parameters -- the training loops optimize only
the maps that remain trainable.

Convention: the LAST axis is the stalk/feature axis; any leading axes are batch.
    forward(x):  (..., d_v) -> (..., d_e)
    jacobian(x): (..., d_v) -> (..., d_e, d_v)   [explicit product, no autograd]

Initialization: He (Kaiming) weights + non-zero uniform bias
U(-1/sqrt(fan_in), 1/sqrt(fan_in)) on every ReLU layer -- the non-zero biases
spread the ReLU thresholds across the input range instead of collapsing them at
the origin -- and Xavier weights + zero bias on a linear output layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn


_ACTIVATIONS = ("relu", "linear", "sigmoid")


class RestrictionMap(nn.Module):
    """Restriction map F: R^{in_dim} -> R^{out_dim}, float64.

    hidden_dims gives the ReLU hidden widths (an int, a sequence, or () for none)
    and activation says what follows the output layer: "relu", "linear" or
    "sigmoid". activation=None takes the default for the depth -- "relu" for a
    lone layer, so the default map is ReLU(Wx + b), and "linear" once there are
    hidden layers, so a deep map's output stays unclamped. Pass it explicitly for
    the other forms: () + "linear" is the affine map Wx + b, and "sigmoid" is
    sigmoid(Wx + b), a map that leaves CPWA and is carried by its Jacobian as a
    local adjoint. identity=True instead builds the fixed scaled identity
    x -> scale * x -- it requires in_dim == out_dim, takes no hidden layers or
    activation, and holds no parameters.
    """

    def __init__(self, in_dim, out_dim, hidden_dims=(), *,
                 activation=None, identity=False, scale=1.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.is_identity = bool(identity)

        if activation is not None and activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose from {list(_ACTIVATIONS)}")

        if self.is_identity:
            if in_dim != out_dim:
                raise ValueError(f"identity map requires in_dim == out_dim, got {in_dim} != {out_dim}")
            if hidden_dims:
                raise ValueError("identity map takes no hidden_dims")
            if activation is not None:
                raise ValueError("identity map takes no activation; it is already linear")
            self.hidden_dims = ()
            self.activation = "linear"          # scale * x: no nonlinearity at all
            self.scale = float(scale)
            self.layers = nn.ModuleList()       # no parameters: intrinsically non-trainable
            return

        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)
        hidden_dims = tuple(hidden_dims)
        dims = (in_dim, *hidden_dims, out_dim)
        if any((not isinstance(d, int)) or d < 1 for d in dims):
            raise ValueError(f"all layer dimensions must be integers >= 1, got {dims}")
        self.hidden_dims = hidden_dims
        self.activation = (("relu" if not hidden_dims else "linear")
                           if activation is None else activation)
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1], dtype=torch.float64)
            for i in range(len(dims) - 1)
        )
        self.reset_parameters()

    @property
    def depth(self):
        """Number of (weight, bias) layers (1 = a single layer)."""
        return len(self.layers)

    def _nonlinearity_after(self, i):
        """What follows layer i: hidden layers are always ReLU, the output layer takes
        `activation`. None means nothing follows (a linear output)."""
        if i < len(self.layers) - 1:
            return "relu"
        return None if self.activation == "linear" else self.activation

    def _relu_after(self, i):
        """Whether a RELU specifically follows layer i -- what the initializer keys off,
        and what marks a layer as contributing a piecewise-affine cell boundary."""
        return self._nonlinearity_after(i) == "relu"

    def reset_parameters(self):
        """He weights + non-zero bias on ReLU layers; Xavier + zero bias otherwise.

        Xavier is the right pairing for a linear output and for a sigmoid one alike --
        He's gain is derived from ReLU's half-rectification, which neither has.
        """
        for i, layer in enumerate(self.layers):
            if self._relu_after(i):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                fan_in = layer.weight.shape[1]
                bound = 1.0 / (fan_in ** 0.5)
                nn.init.uniform_(layer.bias, -bound, bound)
            else:
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        """F(x): (..., in_dim) -> (..., out_dim)."""
        if self.is_identity:
            return self.scale * x
        for i, layer in enumerate(self.layers):
            x = layer(x)
            kind = self._nonlinearity_after(i)
            if kind == "relu":
                x = torch.relu(x)
            elif kind == "sigmoid":
                x = torch.sigmoid(x)
        return x

    @torch.no_grad()
    def _forward_diagonals(self, x):
        """Output F(x) and each nonlinearity's derivative diagonal (no autograd).

        diags[i] belongs to layers[i]; the layers carrying one form a prefix (a layer
        has a diagonal iff i < len(diags)), since only the OUTPUT layer can be linear.
        ReLU contributes its {0, 1} mask, sigmoid contributes phi'(z) = phi(1 - phi).
        Empty for the scaled identity.
        """
        if self.is_identity:
            return self.scale * x, []
        diags = []
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            kind = self._nonlinearity_after(i)
            if kind == "relu":
                d = (h > 0).to(h.dtype)
                diags.append(d)
                h = h * d
            elif kind == "sigmoid":
                h = torch.sigmoid(h)
                diags.append(h * (1.0 - h))
        return h, diags

    def _jacobian_from_diagonals(self, x, diags):
        """Assemble J = D_L W_L ... D_1 W_1 from the per-layer diagonals (no autograd).

        D_i is the diagonal after layer i, present iff i < len(diags). With ReLU
        diagonals this product exposes the piecewise-linear partition of the input
        space; with a sigmoid one it is the local adjoint, the best linear
        approximation to the map's adjoint at x. The assembly is the same either way.
        """
        w0 = self.layers[0].weight
        J = w0.expand(*x.shape[:-1], *w0.shape)          # W_1, (..., d_1, in_dim)
        if diags:
            J = diags[0].unsqueeze(-1) * J               # apply D_1
        for i in range(1, len(self.layers)):
            J = self.layers[i].weight @ J                # then W_{i+1} (broadcast over batch)
            if i < len(diags):
                J = diags[i].unsqueeze(-1) * J           # apply D_{i+1}
        return J.clone()                                 # detach from any expand-view aliasing

    def _identity_jacobian(self, x):
        """The constant Jacobian scale * I of the scaled identity, shape (..., dim, dim)."""
        eye = self.scale * torch.eye(self.in_dim, dtype=x.dtype, device=x.device)
        return eye.expand(*x.shape[:-1], self.in_dim, self.in_dim).clone()

    @torch.no_grad()
    def activation_pattern(self, x):
        """ReLU activation masks, one {0, 1} tensor per ReLU layer (no autograd).

        Each is shape (..., width); the list is empty for the scaled identity. Only
        ReLU layers appear -- a sigmoid output is smooth, so it cuts the input space
        into no cells and has no pattern to report, even though it does contribute a
        diagonal to the Jacobian.
        """
        _, diags = self._forward_diagonals(x)
        return diags[:sum(self._relu_after(i) for i in range(len(self.layers)))]

    @torch.no_grad()
    def jacobian(self, x):
        """Explicit Jacobian J = D_L W_L ... D_1 W_1 (no autograd), shape (..., out_dim, in_dim)."""
        if self.is_identity:
            return self._identity_jacobian(x)
        _, diags = self._forward_diagonals(x)
        return self._jacobian_from_diagonals(x, diags)

    @torch.no_grad()
    def forward_jacobian(self, x):
        """Return (F(x), J(x)) computed in one pass (no autograd).

        Equivalent to (self(x), self.jacobian(x)) but shares the forward work.
        """
        if self.is_identity:
            return self.scale * x, self._identity_jacobian(x)
        out, diags = self._forward_diagonals(x)
        return out, self._jacobian_from_diagonals(x, diags)

    def __repr__(self):
        if self.is_identity:
            return f"RestrictionMap(in_dim={self.in_dim}, out_dim={self.out_dim}, identity=True, scale={self.scale})"
        return (f"RestrictionMap(in_dim={self.in_dim}, out_dim={self.out_dim}, "
                f"hidden_dims={self.hidden_dims}, activation={self.activation!r})")
