"""Restriction maps: small ReLU networks, affine maps, or fixed multiples of the identity."""

from __future__ import annotations

import torch
import torch.nn as nn


class RestrictionMap(nn.Module):
    """A restriction map F: R^in_dim -> R^out_dim, in float64.

    `hidden_dims` ReLU layers, then an output layer followed by `activation`:

        hidden_dims=()       activation "relu" (default)    F(x) = relu(W x + b)
        hidden_dims=()       activation "linear"            F(x) = W x + b
        hidden_dims=[h, ...] activation "linear" (default)  F(x) = W_L relu(... relu(W_1 x + b_1)) + b_L
        hidden_dims=[h, ...] activation "relu"              the same, followed by a relu

    identity=True gives the fixed map F(x) = scale * x, with no parameters.

    The last axis is the stalk axis and leading axes are batch axes. Initialization: He
    weights and biases uniform in +-1/sqrt(fan_in) on layers followed by a relu, Xavier
    weights and zero biases on a linear output layer. Freeze a map with
    requires_grad_(False).
    """

    def __init__(self, in_dim, out_dim, hidden_dims=(), *, activation=None, identity=False,
                 scale=1.0):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.is_identity = identity
        if identity:
            if in_dim != out_dim or hidden_dims or activation is not None:
                raise ValueError("the identity map needs in_dim == out_dim, nothing else")
            self.scale = float(scale)
            self.layers = nn.ModuleList()
            return
        hidden_dims = (hidden_dims,) if isinstance(hidden_dims, int) else tuple(hidden_dims)
        if activation is None:
            activation = "linear" if hidden_dims else "relu"
        if activation not in ("relu", "linear"):
            raise ValueError(f"activation is 'relu' or 'linear', got {activation!r}")
        self.activation = activation
        dims = (in_dim, *hidden_dims, out_dim)
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1], dtype=torch.float64)
                                    for i in range(len(dims) - 1))
        for i, layer in enumerate(self.layers):
            if self._relu_after(i):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                bound = 1.0 / (layer.weight.shape[1] ** 0.5)
                nn.init.uniform_(layer.bias, -bound, bound)
            else:
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _relu_after(self, i):
        return i < len(self.layers) - 1 or self.activation == "relu"

    def forward(self, x):
        """F(x): (..., in_dim) -> (..., out_dim)."""
        if self.is_identity:
            return self.scale * x
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self._relu_after(i):
                x = torch.relu(x)
        return x

    @torch.no_grad()
    def forward_jacobian(self, x):
        """(F(x), J(x)) without autograd: J = D_L W_L ... D_1 W_1, with D_l the relu masks,
        of shape (..., out_dim, in_dim)."""
        if self.is_identity:
            eye = self.scale * torch.eye(self.in_dim, dtype=x.dtype, device=x.device)
            return self.scale * x, eye.expand(*x.shape[:-1], self.in_dim, self.in_dim).clone()
        masks, h = [], x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if self._relu_after(i):
                d = (h > 0).to(h.dtype)
                masks.append(d)
                h = h * d
        w0 = self.layers[0].weight
        J = w0.expand(*x.shape[:-1], *w0.shape)
        if masks:
            J = masks[0].unsqueeze(-1) * J
        for i in range(1, len(self.layers)):
            J = self.layers[i].weight @ J
            if i < len(masks):
                J = masks[i].unsqueeze(-1) * J
        return h, J.clone()

    def jacobian(self, x):
        """J(x), shape (..., out_dim, in_dim)."""
        return self.forward_jacobian(x)[1]
