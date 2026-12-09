"""CellularSheaf: stalks and restriction maps over a graph, the coboundary and the energy.

For an edge e = (u, v) with maps F_u, F_v into the edge stalk R^{d_e},

    (delta x)_e = F_v(x_v) - F_u(x_u),        V(x) = sum_e phi_e((delta x)_e),

with phi_e = 1/2 ||.||^2 unless a cost says otherwise. Vertex values are a list of n
tensors (..., d_v), or one tensor (..., n, d) when every vertex stalk is R^d; leading
axes are batch axes.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .maps import RestrictionMap
from .potentials import SQUARED, as_edge_loss


def _edge_losses(cost, n_edges):
    """One EdgeLoss per edge from None (squared everywhere), a single cost, or a dict
    {edge index: cost} (squared on the edges it leaves out)."""
    if isinstance(cost, dict):
        return [as_edge_loss(cost.get(e, SQUARED)) for e in range(n_edges)]
    return [as_edge_loss(SQUARED if cost is None else cost)] * n_edges


def _offsets(dims):
    offs = [0]
    for d in dims:
        offs.append(offs[-1] + d)
    return offs


class CellularSheaf(nn.Module):
    """A sheaf over `graph` with vertex stalks R^vertex_dim and edge stalks R^edge_dim
    (an int for every vertex / edge, or one per vertex / edge).

    Every edge gets a source map and a target map RestrictionMap(d_v, d_e, hidden_dims);
    replace `source_maps[e]` / `target_maps[e]` to prescribe a map.
    """

    def __init__(self, graph, vertex_dim, edge_dim, hidden_dims=()):
        super().__init__()
        self.graph = graph
        self.vertex_dims = self._dims(vertex_dim, graph.n_vertices)
        self.edge_dims = self._dims(edge_dim, graph.n_edges)
        self.hidden_dims = (hidden_dims,) if isinstance(hidden_dims, int) else tuple(hidden_dims)
        self.source_maps = nn.ModuleList()
        self.target_maps = nn.ModuleList()
        for e, (u, v) in enumerate(graph.edges):
            de = self.edge_dims[e]
            self.source_maps.append(RestrictionMap(self.vertex_dims[u], de, self.hidden_dims))
            self.target_maps.append(RestrictionMap(self.vertex_dims[v], de, self.hidden_dims))

    @staticmethod
    def _dims(spec, count):
        dims = (spec,) * count if isinstance(spec, int) else tuple(spec)
        if len(dims) != count:
            raise ValueError(f"expected {count} stalk dimensions, got {len(dims)}")
        return dims

    def _as_vertex_list(self, x):
        xs = list(x) if isinstance(x, (list, tuple)) else list(x.unbind(dim=-2))
        if len(xs) != self.graph.n_vertices:
            raise ValueError(f"expected {self.graph.n_vertices} vertex values, got {len(xs)}")
        return xs

    def edge_reports(self, x):
        """(z_src, z_tgt): per edge, F_u(x_u) and F_v(x_v), each (..., d_e)."""
        xs = self._as_vertex_list(x)
        z_src, z_tgt = [], []
        for e, (u, v) in enumerate(self.graph.edges):
            z_src.append(self.source_maps[e](xs[u]))
            z_tgt.append(self.target_maps[e](xs[v]))
        return z_src, z_tgt

    def coboundary(self, x):
        """Per edge, (delta x)_e = F_v(x_v) - F_u(x_u), each (..., d_e)."""
        z_src, z_tgt = self.edge_reports(x)
        return [t - s for s, t in zip(z_src, z_tgt)]

    def energy(self, x, cost=None):
        """V(x), shape (...). `cost`: None (squared), an EdgePotential or EdgeLoss for
        every edge, or a dict {edge index: cost}."""
        losses = _edge_losses(cost, self.graph.n_edges)
        z_src, z_tgt = self.edge_reports(x)
        return torch.stack([l.energy(s, t) for l, s, t in zip(losses, z_src, z_tgt)],
                           dim=-1).sum(dim=-1)

    @torch.no_grad()
    def energy_gradient(self, x, cost=None):
        """The gradient of V in every vertex value, from the maps' Jacobians (no autograd),
        in the form of `x`."""
        losses = _edge_losses(cost, self.graph.n_edges)
        xs = self._as_vertex_list(x)
        grads = [torch.zeros_like(xv) for xv in xs]
        for e, (u, v) in enumerate(self.graph.edges):
            zu, Ju = self.source_maps[e].forward_jacobian(xs[u])
            zv, Jv = self.target_maps[e].forward_jacobian(xs[v])
            grads[u] = grads[u] + torch.einsum("...oi,...o->...i", Ju, losses[e].grad_u(zu, zv))
            grads[v] = grads[v] + torch.einsum("...oi,...o->...i", Jv, losses[e].grad_v(zu, zv))
        return grads if isinstance(x, (list, tuple)) else torch.stack(grads, dim=-2)

    @torch.no_grad()
    def coboundary_matrix(self, x):
        """delta linearized at one (unbatched) state x: (sum_e d_e, sum_v d_v)."""
        xs = self._as_vertex_list(x)
        v_off, e_off = _offsets(self.vertex_dims), _offsets(self.edge_dims)
        delta = torch.zeros(e_off[-1], v_off[-1], dtype=xs[0].dtype, device=xs[0].device)
        for e, (u, v) in enumerate(self.graph.edges):
            rows = slice(e_off[e], e_off[e + 1])
            delta[rows, v_off[u]:v_off[u + 1]] = -self.source_maps[e].jacobian(xs[u])
            delta[rows, v_off[v]:v_off[v + 1]] = self.target_maps[e].jacobian(xs[v])
        return delta

    def laplacian_matrix(self, x):
        """The sheaf Laplacian delta^T delta linearized at x: the Hessian of the squared
        energy on x's ReLU cell, (sum_v d_v, sum_v d_v)."""
        delta = self.coboundary_matrix(x)
        return delta.T @ delta
