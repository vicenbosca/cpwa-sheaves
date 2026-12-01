"""Joint dynamics: relax the hidden vertices and learn the restriction maps together.

The graph's FREE vertices are hidden (they never carry data); the STUBBORN vertices
are pinned at the data. The energy is descended on two timescales, the hidden codes
by one optimizer and the restriction-map parameters by another, each with its own
step size.

One outer step is `inner_steps` updates of the hidden codes followed by one update
of the maps. In the default "sequential" update the map gradient is taken at the
freshly updated codes; the "simultaneous" update takes both gradients at the same
state (a forward-Euler step of the joint flow, defined for inner_steps = 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .dynamics import make_optimizer, descend


@dataclass
class JointTrainResult:
    """train_joint outcome. codes: learned hidden codes, one (M, d_v) per free vertex."""
    energies: torch.Tensor
    codes: list = field(default_factory=list)
    steps: int = 0
    trajectory: list = field(default_factory=list)


def _two_timescale(fast_vars, slow_vars, loss_fn, *, inner_steps, outer_steps,
                   fast_opt, slow_opt, update="sequential", before_slow=None,
                   record=None, tol=None):
    """One outer step = `inner_steps` fast updates, then one slow update.

    Each optimizer only owns its own variables, so the fast phase moves only the
    fast group and the slow phase only the slow group. Either group may be empty.
    Energy trace / trajectory / tol are handled by the shared `descend` loop, so
    energies = [E_0, ..., E_final] aligned with the trajectory. `before_slow`, if
    given, is called right before every slow step.
    """
    if update == "sequential":
        def outer_step():
            # Each optimizer zeros only its OWN group's grads, so a backward() in the
            # fast phase leaves stale grads on the slow vars; slow_opt.zero_grad()
            # clears them before the slow step, which therefore descends a clean
            # gradient taken at the freshly-relaxed fast state.
            for _ in range(inner_steps):
                if fast_vars:
                    fast_opt.zero_grad()
                    loss_fn().backward()
                    fast_opt.step()
            if slow_vars:
                slow_opt.zero_grad()
                loss_fn().backward()
                if before_slow is not None:
                    before_slow()
                slow_opt.step()
    elif update == "simultaneous":
        if inner_steps != 1:
            raise ValueError("the simultaneous update is defined for inner_steps = 1")

        def outer_step():
            if fast_vars:
                fast_opt.zero_grad()
            if slow_vars:
                slow_opt.zero_grad()
            loss_fn().backward()
            if fast_vars:
                fast_opt.step()
            if slow_vars:
                if before_slow is not None:
                    before_slow()
                slow_opt.step()
    else:
        raise ValueError(f"update must be 'sequential' or 'simultaneous', got {update!r}")

    return descend(outer_step, loss_fn, steps=outer_steps, record=record, tol=tol)


def _initial_codes(sheaf, hidden_idx, init_codes, M, ref, hidden_scale):
    """Starting hidden codes: the given ones (validated, copied) or fresh randn."""
    if init_codes is None:
        return [torch.randn(M, sheaf.vertex_dims[v], dtype=ref.dtype, device=ref.device)
                * hidden_scale for v in hidden_idx]
    codes = list(init_codes)
    if len(codes) != len(hidden_idx):
        raise ValueError(f"init_codes must have one entry per free vertex "
                         f"({len(hidden_idx)}), got {len(codes)}")
    out = []
    for c, v in zip(codes, hidden_idx):
        want = (M, sheaf.vertex_dims[v])
        if tuple(c.shape) != want:
            raise ValueError(f"init_codes for vertex {v}: expected shape {want}, "
                             f"got {tuple(c.shape)}")
        out.append(c.detach().clone().to(dtype=ref.dtype, device=ref.device))
    return out


def train_joint(sheaf, patterns, *, inner_steps=5, outer_steps=500,
                hidden_optimizer="adam", hidden_lr=0.05, hidden_hparams=None,
                map_optimizer="adam", map_lr=0.01, map_weight_decay=0.0,
                map_hparams=None, hidden_scale=1.0, init_codes=None, cost=None,
                tol=None, record=None, update="sequential", before_map_step=None):
    """Learn the maps so the patterns have low energy, relaxing the hidden codes.

    Args:
        sheaf: CellularSheaf with free (hidden) and stubborn (data) vertices.
        patterns: vertex data with M leading axis (dense (M, n, d_v) or list of
            (M, d_v[v])). Only the STUBBORN positions are used as data; the hidden
            vertices get fresh per-pattern codes.
        inner_steps: hidden-code steps per map step.
        hidden_optimizer/hidden_lr/hidden_hparams: optimizer for the codes, its step
            size, and a dict of its shape hyperparameters.
        map_optimizer/map_lr/map_hparams: the same for the restriction maps.
        map_weight_decay: L2 weight decay on the maps.
        hidden_scale: std of the initial random hidden codes (unused when
            init_codes is given).
        init_codes: where the hidden codes START, one (M, d_v[v]) tensor per free
            vertex in ascending vertex order -- the shape train_joint returns.
            Copied, never mutated. Default: drawn at random.
        cost, tol: energy / early-stop settings.
        record: optional () -> value, called for the initial state and after each
            outer step, collected into `trajectory`.
        update: "sequential" (the map gradient at the freshly updated codes) or
            "simultaneous" (both gradients at the same state).
        before_map_step: optional (sheaf, codes) -> None, called right before every
            map step, with the gradients already computed -- the state is then
            (codes after step k, maps after step k - 1).

    Returns:
        JointTrainResult(energies, codes, steps, trajectory).
    """
    graph = sheaf.graph
    data_idx = list(graph.stubborn_vertices)
    hidden_idx = list(graph.free_vertices)
    if not hidden_idx:
        raise ValueError("train_joint needs free (hidden) vertices")
    if not data_idx:
        raise ValueError("train_joint needs stubborn (data) vertices to pin patterns")

    data_vals = [p.detach() for p in sheaf._as_vertex_list(patterns)]
    ref = data_vals[data_idx[0]]
    M = ref.shape[0]

    codes = [c.requires_grad_(True) for c in
             _initial_codes(sheaf, hidden_idx, init_codes, M, ref, hidden_scale)]

    xs = [None] * graph.n_vertices
    for v in data_idx:
        xs[v] = data_vals[v]
    for j, v in enumerate(hidden_idx):
        xs[v] = codes[j]

    slow_vars = [p for p in sheaf.parameters() if p.requires_grad]
    if not slow_vars:
        raise ValueError("no trainable parameters (all restriction maps are frozen)")

    fast_opt = make_optimizer(codes, hidden_optimizer, hidden_lr, **(hidden_hparams or {}))
    slow_opt = make_optimizer(slow_vars, map_optimizer, map_lr,
                              weight_decay=map_weight_decay, **(map_hparams or {}))
    before_slow = (None if before_map_step is None
                   else lambda: before_map_step(sheaf, codes))
    energies, trajectory, n = _two_timescale(
        codes, slow_vars, lambda: sheaf.energy(xs, cost=cost).mean(),
        inner_steps=inner_steps, outer_steps=outer_steps,
        fast_opt=fast_opt, slow_opt=slow_opt, update=update, before_slow=before_slow,
        record=record, tol=tol)

    return JointTrainResult(energies=energies, codes=[c.detach() for c in codes],
                            steps=n, trajectory=trajectory)
