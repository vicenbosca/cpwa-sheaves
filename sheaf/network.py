"""A feedforward ReLU network as a sheaf on a path, one edge per layer:

    x --[ relu(W_0 x + b_0) | id ]-- h --[ W_1 h + b_1 | id ]-- y

Vertex v holds layer v; the input and output vertices are stubborn, the hidden ones free.
Training pins x and y and relaxes h together with the maps (joint diffusion); prediction
pins x and relaxes everything downstream.
"""

from __future__ import annotations

import torch

from .dynamics import minimize
from .graph import Graph
from .infer import infer
from .joint import train_joint
from .maps import RestrictionMap
from .potentials import CrossEntropyLoss
from .sheaf import CellularSheaf


def feedforward_sheaf(layer_dims):
    """The sheaf of the network with widths layer_dims = [n_0, n_1, ..., n_out]: relu
    layers, an affine last layer, identity target maps."""
    dims = [int(d) for d in layer_dims]
    if len(dims) < 3:
        raise ValueError(f"a network needs a hidden layer, got widths {dims}")
    graph = Graph.path(len(dims), stubborn=[0, len(dims) - 1])
    # CellularSheaf draws default maps before these replace them; the initial weights a
    # seed gives depend on that draw.
    sheaf = CellularSheaf(graph, vertex_dim=dims, edge_dim=dims[1:])
    last = graph.n_edges - 1
    for e in range(graph.n_edges):
        sheaf.source_maps[e] = RestrictionMap(
            dims[e], dims[e + 1], activation=("linear" if e == last else "relu"))
        sheaf.target_maps[e] = RestrictionMap(dims[e + 1], dims[e + 1], identity=True)
    return sheaf


def supervised_state(sheaf, X, Y=None, hidden=None):
    """The state [X, hidden..., Y] for inputs X (M, n_0) and labels Y (M, n_out); the
    hidden layers and Y default to zeros."""
    dims = sheaf.vertex_dims
    zeros = lambda d: torch.zeros(*X.shape[:-1], d, dtype=X.dtype, device=X.device)
    hidden = ([zeros(dims[v]) for v in sheaf.graph.free_vertices] if hidden is None
              else list(hidden))
    return [X] + hidden + [zeros(dims[-1]) if Y is None else Y]


def forward(sheaf, X):
    """The forward pass: the source maps composed along the path."""
    h = X
    for e in range(sheaf.graph.n_edges):
        h = sheaf.source_maps[e](h)
    return h


def relax(sheaf, X, *, optimizer="momentum", step=None, steps=20000, tol=1e-16, **hparams):
    """Prediction by inference: X pinned at the input vertex, every other vertex relaxed
    from zero. `step` is the learning rate (default: infer's)."""
    rate = {} if step is None else {"lr": step}
    return infer(sheaf, supervised_state(sheaf, X), free=range(1, sheaf.graph.n_vertices),
                 optimizer=optimizer, steps=steps, tol=tol, **rate, **hparams)


def mse(pred, target):
    """Mean squared error over every entry."""
    return ((pred - target) ** 2).mean()


_SIGMOID_CE = CrossEntropyLoss("sigmoid")


def bce(logits, target):
    """Binary cross-entropy of 0/1 targets against logits, averaged over patterns."""
    return _SIGMOID_CE.energy(logits, target).mean()


def _sampler(sheaf, steps, every, loss, data, val):
    """A `record` hook: (step, train loss, test loss[, val loss]) at every `every`-th step
    and the last one, None at the others."""
    Xa, Ya, Xb, Yb = data
    seen = [-1]

    def sample():
        seen[0] += 1
        if seen[0] % every and seen[0] != steps:
            return None
        with torch.no_grad():
            row = (seen[0], loss(forward(sheaf, Xa), Ya).item(),
                   loss(forward(sheaf, Xb), Yb).item())
            return row if val is None else row + (loss(forward(sheaf, val[0]), val[1]).item(),)
    return sample


def _history(rows, val):
    hist = {"step": [r[0] for r in rows], "train": [r[1] for r in rows],
            "test": [r[2] for r in rows]}
    if val is not None:
        hist["val"] = [r[3] for r in rows]
    return hist


def train_curve(dims, steps, data, *, hidden_lr, map_optimizer, map_lr, hidden_optimizer="gd",
                map_hparams=None, every=None, seed=42, cost=None, loss=None, val=None,
                update="sequential", before_map_step=None):
    """Train the network with widths `dims` by joint diffusion for `steps` steps.

    data: (X_train, Y_train, X_test, Y_test). hidden_optimizer / hidden_lr: the flow on the
    hidden stalks; map_optimizer / map_lr / map_hparams: the flow on the maps. cost: the
    edge costs of the energy (default squared). loss: what the curves report (default
    mse). val: an optional (X, Y) recorded beside train and test. every: the recording
    interval (default steps // 400). update, before_map_step: passed to train_joint.

    Returns (sheaf, hist), hist holding "step", "train", "test" (and "val") lists.
    """
    Xa, Ya, _, _ = data
    loss = mse if loss is None else loss
    torch.manual_seed(seed)
    sh = feedforward_sheaf(dims)
    every = max(1, steps // 400) if every is None else every
    res = train_joint(sh, supervised_state(sh, Xa, Ya), steps=steps,
                      hidden_optimizer=hidden_optimizer, hidden_lr=hidden_lr,
                      map_optimizer=map_optimizer, map_lr=map_lr,
                      map_hparams=dict(map_hparams or {}), cost=cost,
                      record=_sampler(sh, steps, every, loss, data, val),
                      update=update, before_map_step=before_map_step)
    return sh, _history([r for r in res.trajectory if r is not None], val)


def backprop_curve(dims, steps, data, *, optimizer="adam", lr=1e-2, every=None, seed=42,
                   loss=None, val=None):
    """The same network, from the same initial weights, trained by backpropagation on
    `loss` (default mse). Arguments and return as in train_curve."""
    Xa, Ya, _, _ = data
    loss = mse if loss is None else loss
    torch.manual_seed(seed)
    sh = feedforward_sheaf(dims)
    every = max(1, steps // 400) if every is None else every
    res = minimize([p for p in sh.parameters() if p.requires_grad],
                   lambda: loss(forward(sh, Xa), Ya), optimizer=optimizer, lr=lr,
                   steps=steps, record=_sampler(sh, steps, every, loss, data, val))
    return sh, _history([r for r in res.trajectory if r is not None], val)
