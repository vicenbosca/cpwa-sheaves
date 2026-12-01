"""Inference: relax free vertex values to minimize the sheaf energy.

With the restriction maps frozen, infer() drives the FREE vertices toward a
low-energy configuration while holding the STUBBORN (pinned) vertices fixed.

Free vs pinned defaults to the graph's free/stubborn labelling and can be
overridden per call: pass `free=[...]` to pin a cue (the listed vertices evolve,
the rest are held at their x0 values).

Optimizers: every name of dynamics.make_optimizer uses autograd (via
dynamics.minimize); "euler" uses the explicit energy gradient (no autograd),
i.e. forward-Euler gradient descent, which keeps the ReLU partition visible.

infer() does not mutate the input, and restores the maps' grad state on exit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ._util import frozen_grad, in_form, resolve_free
from .dynamics import minimize, descend


@dataclass
class InferResult:
    """Outcome of infer().

    x: settled vertex values, in the same form as the input (dense tensor or list).
    energies: [E(x_0), ..., E(x_final)] -- energies[-1] is the settled energy.
    trajectory: per-step full-state snapshots (initial first) if record=True, else [].
    steps: number of steps actually run.
    """
    x: object
    energies: torch.Tensor
    trajectory: list = field(default_factory=list)
    steps: int = 0


def infer(sheaf, x0, *, free=None, optimizer="adam", lr=1e-2, steps=200,
          cost=None, tol=None, record=False, **hparams):
    """Relax the free vertices of `sheaf` from initial state `x0`.

    Args:
        sheaf: CellularSheaf; its restriction maps are frozen during inference.
        x0: initial vertex values -- a list of per-vertex tensors, or a dense
            (..., n, d_v) tensor when the vertex stalks are uniform. Pinned
            vertices keep their x0 values.
        free: vertices that evolve. Default: the graph's free vertices. Override
            with an iterable of indices to pin a cue (the rest are held fixed).
        optimizer: a name of dynamics.make_optimizer, or "euler".
        lr, steps, tol: dynamics settings.
        **hparams: shape hyperparameters for the chosen optimizer (see
            make_optimizer). Not accepted with "euler", which integrates the
            explicit gradient directly and builds no optimizer.
        cost: the edge cost defining the energy to descend (default: Squared, the
            Dirichlet energy, whose gradient flow is heat flow).
        record: if True, record the full-state trajectory.

    Returns:
        InferResult(x, energies, trajectory, steps).
    """
    free_idx = resolve_free(sheaf.graph, free)
    xs = [xv.detach().clone() for xv in sheaf._as_vertex_list(x0)]
    is_dense = not isinstance(x0, (list, tuple))

    snapshot = lambda: in_form([xv.detach().clone() for xv in xs], is_dense)

    def result(energies, trajectory, n):
        return InferResult(x=in_form([xv.detach() for xv in xs], is_dense),
                           energies=energies, trajectory=trajectory, steps=n)

    if not free_idx:                                    # nothing to relax
        with torch.no_grad():
            e0 = float(sheaf.energy(xs, cost=cost).sum())
        return result(torch.tensor([e0], dtype=torch.float64),
                      [snapshot()] if record else [], 0)

    if optimizer == "euler":
        if hparams:
            raise ValueError(
                f"'euler' integrates the explicit gradient and builds no optimizer, "
                f"so it takes no {sorted(hparams)}")

        def step():
            grads = sheaf.energy_gradient(xs, cost=cost)
            for v in free_idx:
                xs[v] = xs[v] - lr * grads[v]

        energies, trajectory, n = descend(
            step, lambda: sheaf.energy(xs, cost=cost).sum(),
            steps=steps, record=(snapshot if record else None), tol=tol)
        return result(energies, trajectory, n)

    # autograd path: free vertices are leaf variables, pinned stay constant
    for v in free_idx:
        xs[v] = xs[v].requires_grad_(True)
    variables = [xs[v] for v in free_idx]
    with frozen_grad(sheaf):
        res = minimize(variables, lambda: sheaf.energy(xs, cost=cost).sum(),
                       optimizer=optimizer, lr=lr, steps=steps,
                       record=(snapshot if record else None), tol=tol, **hparams)
    return result(res.energies, res.trajectory, res.steps)
