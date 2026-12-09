"""train_joint: joint diffusion of the hidden vertices and the restriction maps."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .dynamics import descend, make_optimizer


@dataclass
class JointTrainResult:
    """energies: the mean energy before the first step and after each one; codes: the
    final hidden values, one (M, d_v) tensor per free vertex; trajectory: what `record`
    returned; steps: the steps run."""
    energies: torch.Tensor
    codes: list = field(default_factory=list)
    steps: int = 0
    trajectory: list = field(default_factory=list)


def train_joint(sheaf, patterns, *, steps=500, hidden_optimizer="adam", hidden_lr=0.05,
                hidden_hparams=None, map_optimizer="adam", map_lr=0.01, map_hparams=None,
                cost=None, record=None, update="sequential", before_map_step=None):
    """Descend the mean energy over M patterns in the hidden (free) vertices and the
    trainable map parameters at once, each with its own flow.

    patterns: the data on the stubborn vertices, as a list of (M, d_v) tensors or one
        (M, n, d) tensor; the entries at free vertices are ignored. The hidden values
        start from a standard normal draw.
    hidden_optimizer, hidden_lr, hidden_hparams: the flow on the hidden values.
    map_optimizer, map_lr, map_hparams: the flow on the maps.
    update: "sequential" takes a hidden step and then a map step at the new hidden
        values; "simultaneous" takes both gradients at the same state.
    before_map_step: called as before_map_step(sheaf, codes) right before each map
        step, its gradient already computed.
    record: called before the first step and after each one; its values form the
        trajectory.
    """
    if update not in ("sequential", "simultaneous"):
        raise ValueError(f"update is 'sequential' or 'simultaneous', got {update!r}")
    graph = sheaf.graph
    data = [p.detach() for p in sheaf._as_vertex_list(patterns)]
    ref = data[graph.stubborn_vertices[0]]
    codes = [torch.randn(ref.shape[0], sheaf.vertex_dims[v], dtype=ref.dtype,
                         device=ref.device).requires_grad_(True) for v in graph.free_vertices]
    xs = list(data)
    for v, c in zip(graph.free_vertices, codes):
        xs[v] = c
    params = [p for p in sheaf.parameters() if p.requires_grad]
    hidden_opt = make_optimizer(codes, hidden_optimizer, hidden_lr, **(hidden_hparams or {}))
    map_opt = make_optimizer(params, map_optimizer, map_lr, **(map_hparams or {}))
    energy = lambda: sheaf.energy(xs, cost=cost).mean()

    def step():
        hidden_opt.zero_grad()
        if update == "simultaneous":
            map_opt.zero_grad()
        energy().backward()
        hidden_opt.step()
        if update == "sequential":
            map_opt.zero_grad()
            energy().backward()
        if before_map_step is not None:
            before_map_step(sheaf, codes)
        map_opt.step()

    energies, trajectory, n = descend(step, energy, steps=steps, record=record)
    return JointTrainResult(energies=energies, codes=[c.detach() for c in codes], steps=n,
                            trajectory=trajectory)
