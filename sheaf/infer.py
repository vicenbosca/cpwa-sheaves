"""infer: run a flow on the free vertices, the others held at their starting values."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .dynamics import minimize


@dataclass
class InferResult:
    """x: the final state, in the form of x0; energies: [V(x_0), ..., V(x_final)];
    trajectory: every state from x0 on when record=True; steps: the steps run."""
    x: object
    energies: torch.Tensor
    trajectory: list = field(default_factory=list)
    steps: int = 0


def infer(sheaf, x0, *, free=None, optimizer="adam", lr=1e-2, steps=200, cost=None,
          tol=None, record=False, **hparams):
    """Descend the energy of `sheaf` from x0 over the free vertices; the maps stay fixed.

    x0: a list of per-vertex tensors (..., d_v), or one tensor (..., n, d).
    free: the vertices that move (default: the graph's free vertices).
    optimizer, lr, **hparams: the flow (see sheaf.dynamics). cost: the edge costs (see
    CellularSheaf.energy). tol: stop once the energy changes by less than tol. x0 is not
    modified. Returns an InferResult.
    """
    free = list(sheaf.graph.free_vertices) if free is None else sorted(set(free))
    xs = [xv.detach().clone() for xv in sheaf._as_vertex_list(x0)]
    dense = not isinstance(x0, (list, tuple))
    form = lambda vals: torch.stack(vals, dim=-2) if dense else vals
    snapshot = lambda: form([xv.detach().clone() for xv in xs])

    for v in free:
        xs[v] = xs[v].requires_grad_(True)
    frozen = [(p, p.requires_grad) for p in sheaf.parameters()]
    for p, _ in frozen:
        p.requires_grad_(False)
    try:
        res = minimize([xs[v] for v in free], lambda: sheaf.energy(xs, cost=cost).sum(),
                       optimizer=optimizer, lr=lr, steps=steps,
                       record=snapshot if record else None, tol=tol, **hparams)
    finally:
        for p, requires_grad in frozen:
            p.requires_grad_(requires_grad)
    return InferResult(x=form([xv.detach() for xv in xs]), energies=res.energies,
                       trajectory=res.trajectory, steps=res.steps)
