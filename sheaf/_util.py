"""Small shared helpers used across the package (internal)."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .graph import _check_vertex


def resolve_free(graph, free):
    """Validated, sorted, de-duplicated free-vertex indices (default: graph's free)."""
    if free is None:
        return list(graph.free_vertices)
    return sorted({_check_vertex(v, graph.n_vertices) for v in free})


def in_form(vals, is_dense):
    """Assemble a list of per-vertex tensors into the caller's input form.

    is_dense=True stacks along the vertex axis -> (..., n, d_v); otherwise the
    list is returned unchanged.
    """
    vals = list(vals)
    return torch.stack(vals, dim=-2) if is_dense else vals


@contextmanager
def frozen_grad(module):
    """Temporarily disable requires_grad on a module's parameters (restored on exit)."""
    saved = [(p, p.requires_grad) for p in module.parameters()]
    try:
        for p, _ in saved:
            p.requires_grad_(False)
        yield
    finally:
        for p, rg in saved:
            p.requires_grad_(rg)
