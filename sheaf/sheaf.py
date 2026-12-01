"""Cellular sheaf: the central assembly.

A CellularSheaf attaches, to a graph, a vertex stalk R^{d_v[v]} at each vertex
and an edge stalk R^{d_e[e]} at each edge, together with two restriction maps per
edge e = (u, v):

    F_{u<=e}: R^{d_v[u]} -> R^{d_e[e]}   (source map)
    F_{v<=e}: R^{d_v[v]} -> R^{d_e[e]}   (target map)

From vertex values x it forms the per-edge coboundary and the energy

    (delta x)_e = F_{v<=e}(x_v) - F_{u<=e}(x_u)
    E(x)        = sum_e  loss( F_{u<=e}(x_u), F_{v<=e}(x_v) )

where `loss` is any EdgePotential (via as_edge_loss) or two-sided EdgeLoss. The
cost is chosen per call rather than stored on the sheaf, and may differ from edge
to edge (pass a {edge index: cost} dict or a per-edge sequence) -- so one family of
edges can carry a different potential from another.

Sign convention: the coboundary here is target - source. (A global sign flip
would leave the energy, gradient, and Laplacian L = delta^T delta unchanged,
since none of them depend on the sign of delta -- but target - source is what
we implement.)

Stalk dimensions may be uniform (pass a single int for vertex_dim / edge_dim) or
heterogeneous (pass a per-vertex / per-edge sequence). The maps are UNTIED (one
per edge-endpoint) and share one architecture (hidden_dims).

Data layout: the LAST axis is the stalk/feature axis; leading axes are batch.
Vertex values are given as a LIST of n tensors [x_v : (..., d_v[v])]; when the
sheaf is uniform, a dense tensor (..., n, d_v) is accepted and unbound for you.
Per-edge quantities (coboundary, reports) are returned as lists, since edge
stalks may differ in dimension.

Edges are visited one at a time and every leading (batch) axis is vectorized, in
one path for every stalk layout.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ._util import in_form
from .maps import RestrictionMap
from .potentials import SQUARED, as_edge_loss


def _expand_dims(spec, count, name):
    """Normalize an int (uniform) or length-`count` sequence to a tuple of ints >= 1."""
    if isinstance(spec, int) and not isinstance(spec, bool):
        dims = (spec,) * count
    else:
        dims = tuple(spec)
        if len(dims) != count:
            raise ValueError(f"{name} sequence must have length {count}, got {len(dims)}")
    if any((not isinstance(d, int)) or isinstance(d, bool) or d < 1 for d in dims):
        raise ValueError(f"{name} entries must be integers >= 1, got {dims}")
    return dims


def _resolve_costs(cost, n_edges):
    """One EdgeLoss per edge from a single cost, a {edge index: cost} dict, or a
    per-edge sequence. None -- as a whole or as an entry -- means the squared
    potential, so a single cost applies to every edge as before.

    A per-edge cost lets one family of edges carry a different potential from
    another: squared on the data edges and L1 on anchor edges, say.
    """
    if isinstance(cost, dict):
        stray = [e for e in cost if isinstance(e, bool) or not isinstance(e, int)
                 or not 0 <= e < n_edges]
        if stray:
            raise ValueError(f"cost keys must be edge indices in [0, {n_edges}), "
                             f"got {sorted(stray, key=repr)}")
        entries = [cost.get(e) for e in range(n_edges)]
    elif isinstance(cost, (list, tuple)):
        if len(cost) != n_edges:
            raise ValueError(
                f"per-edge cost sequence must have length {n_edges}, got {len(cost)}")
        entries = list(cost)
    else:
        return [as_edge_loss(SQUARED if cost is None else cost)] * n_edges
    return [as_edge_loss(SQUARED if c is None else c) for c in entries]


def _offsets(dims):
    """Block start offsets: offs[i] is the start column/row of block i, offs[-1] = total."""
    offs = [0]
    for d in dims:
        offs.append(offs[-1] + d)
    return offs


class CellularSheaf(nn.Module):
    """Cellular sheaf with untied ReLU restriction maps over a graph."""

    def __init__(self, graph, vertex_dim, edge_dim, hidden_dims=()):
        """
        Args:
            graph: a Graph (provides n_vertices, edges, n_edges).
            vertex_dim: int (uniform d_v) or a length-n_vertices sequence.
            edge_dim: int (uniform d_e) or a length-n_edges sequence.
            hidden_dims: hidden-layer widths shared by every learnable restriction
                map (int, sequence, or () for the single layer ReLU(Wx+b)). To hold
                a prescribed (non-trainable) map, replace an individual
                source_maps[e]/target_maps[e] with a fixed identity
                RestrictionMap(d, d, identity=True), or freeze a learnable map in
                place with requires_grad=False.
        """
        super().__init__()
        self.graph = graph
        self.vertex_dims = _expand_dims(vertex_dim, graph.n_vertices, "vertex_dim")
        self.edge_dims = _expand_dims(edge_dim, graph.n_edges, "edge_dim")
        self.hidden_dims = (hidden_dims,) if isinstance(hidden_dims, int) else tuple(hidden_dims)
        self.is_uniform = (len(set(self.vertex_dims)) <= 1
                          and len(set(self.edge_dims)) <= 1)
        self._vertex_uniform = len(set(self.vertex_dims)) <= 1

        self.source_maps = nn.ModuleList()
        self.target_maps = nn.ModuleList()
        for e, (u, v) in enumerate(graph.edges):
            de = self.edge_dims[e]
            self.source_maps.append(RestrictionMap(self.vertex_dims[u], de, self.hidden_dims))
            self.target_maps.append(RestrictionMap(self.vertex_dims[v], de, self.hidden_dims))

    # -- vertex-data plumbing ----------------------------------------------

    def _as_vertex_list(self, x):
        """Normalize vertex values to a list of n tensors [x_v : (..., d_v[v])].

        Accepts a list of per-vertex tensors, or -- when the VERTEX stalks are
        uniform (edge dims are irrelevant here) -- a dense (..., n, d_v) tensor.
        Validates per-vertex feature dims and the float64 convention.
        """
        n = self.graph.n_vertices
        if isinstance(x, (list, tuple)):
            xs = list(x)
            if len(xs) != n:
                raise ValueError(f"expected {n} vertex tensors, got {len(xs)}")
            for v, xv in enumerate(xs):
                if xv.shape[-1] != self.vertex_dims[v]:
                    raise ValueError(
                        f"vertex {v}: expected last dim {self.vertex_dims[v]}, "
                        f"got shape {tuple(xv.shape)}")
                if xv.dtype != torch.float64:
                    raise TypeError(
                        f"vertex {v}: expected float64, got {xv.dtype} "
                        f"(this project uses float64 throughout)")
            return xs
        if not self._vertex_uniform:
            raise ValueError(
                "sheaf with heterogeneous vertex stalks requires a list of "
                "per-vertex tensors, not a dense tensor")
        dv = self.vertex_dims[0]
        if x.dim() < 2 or x.shape[-2] != n or x.shape[-1] != dv:
            raise ValueError(
                f"dense vertex tensor must have shape (..., {n}, {dv}), got {tuple(x.shape)}")
        if x.dtype != torch.float64:
            raise TypeError(
                f"vertex values must be float64, got {x.dtype} "
                f"(this project uses float64 throughout)")
        return list(x.unbind(dim=-2))

    # -- reports, coboundary, energy ---------------------------------------

    def edge_reports(self, x):
        """The two endpoint reports per edge.

        Returns (z_src, z_tgt): lists of n_edges tensors, each (..., d_e[e]).
        """
        xs = self._as_vertex_list(x)
        z_src, z_tgt = [], []
        for e, (u, v) in enumerate(self.graph.edges):
            z_src.append(self.source_maps[e](xs[u]))
            z_tgt.append(self.target_maps[e](xs[v]))
        return z_src, z_tgt

    def coboundary(self, x):
        """Per-edge coboundary (delta x)_e = F_{t(e)}(x_{t(e)}) - F_{s(e)}(x_{s(e)}).

        Returns a list of n_edges tensors, each (..., d_e[e]).
        """
        z_src, z_tgt = self.edge_reports(x)
        return [t - s for s, t in zip(z_src, z_tgt)]

    def per_edge_energy(self, x, cost=None):
        """Per-edge energy loss_e(z_src_e, z_tgt_e). Returns (..., n_edges)."""
        losses = _resolve_costs(cost, self.graph.n_edges)
        z_src, z_tgt = self.edge_reports(x)
        if not z_src:
            xs = self._as_vertex_list(x)
            return torch.zeros((*xs[0].shape[:-1], 0),
                              dtype=xs[0].dtype, device=xs[0].device)
        return torch.stack([l.energy(s, t) for l, s, t in zip(losses, z_src, z_tgt)], dim=-1)

    def energy(self, x, cost=None):
        """Total energy E(x) = sum_e loss_e(z_src_e, z_tgt_e), summed over edges only.

        Batch axes are preserved: (..., n, d_v) or list input -> (...). `cost` is an
        EdgePotential or EdgeLoss applied to every edge (default: SquaredPotential),
        or -- to give different edges different potentials -- a {edge index: cost}
        dict or a length-n_edges sequence, where a missing/None entry means squared.
        """
        return self.per_edge_energy(x, cost).sum(dim=-1)

    @torch.no_grad()
    def energy_gradient(self, x, cost=None):
        """Explicit gradient of E w.r.t. vertex values (no autograd).

        Uses the chain rule dE/dx_w = sum_{e incident to w} J_{w<=e}^T (d loss / d z_w).
        Returns the same form as `x` (list, or dense tensor if `x` was dense).
        """
        losses = _resolve_costs(cost, self.graph.n_edges)
        xs = self._as_vertex_list(x)
        grads = [torch.zeros_like(xv) for xv in xs]
        for e, (u, v) in enumerate(self.graph.edges):
            zu, Ju = self.source_maps[e].forward_jacobian(xs[u])   # (..., d_e), (..., d_e, d_v[u])
            zv, Jv = self.target_maps[e].forward_jacobian(xs[v])
            gu = losses[e].grad_u(zu, zv)
            gv = losses[e].grad_v(zu, zv)
            grads[u] = grads[u] + torch.einsum("...oi,...o->...i", Ju, gu)
            grads[v] = grads[v] + torch.einsum("...oi,...o->...i", Jv, gv)
        return in_form(grads, not isinstance(x, (list, tuple)))

    def sheaf_laplacian(self, x, cost=None):
        """The nonlinear sheaf Laplacian applied to x: L(x) = delta^T grad f(delta x).

        This is exactly the energy gradient, L(x) = grad E(x): the state-dependent
        (Hansen-Ghrist) sheaf Laplacian of the CPWA sheaf. With linear maps and the
        squared cost it collapses to the linear action L_F x, so there
        L(x) == laplacian_matrix(x) @ x; with ReLU maps or a non-squared cost it is
        the genuine nonlinear operator and has no single matrix. Returns the same
        form as `x` (list, or dense tensor if `x` was dense).
        """
        return self.energy_gradient(x, cost)

    # -- linearized diagnostics (squared / Dirichlet case) -----------------

    @torch.no_grad()
    def coboundary_matrix(self, x):
        """Linearized coboundary delta at x, as a dense (sum_e d_e, sum_v d_v) matrix.

        The row block of edge e = (u, v) holds -J_{u<=e} in u's columns and the
        target Jacobian J_{v<=e} in v's columns. Requires a single (unbatched) config.
        """
        xs = self._as_vertex_list(x)
        if any(xv.dim() != 1 for xv in xs):
            raise ValueError("coboundary_matrix requires a single (unbatched) configuration")
        v_off = _offsets(self.vertex_dims)
        e_off = _offsets(self.edge_dims)
        delta = torch.zeros(e_off[-1], v_off[-1], dtype=xs[0].dtype, device=xs[0].device)
        for e, (u, v) in enumerate(self.graph.edges):
            Ju = self.source_maps[e].jacobian(xs[u])       # (d_e, d_v[u])
            Jv = self.target_maps[e].jacobian(xs[v])       # (d_e, d_v[v])
            r = slice(e_off[e], e_off[e + 1])
            delta[r, v_off[u]:v_off[u + 1]] = -Ju
            delta[r, v_off[v]:v_off[v + 1]] = Jv
        return delta

    def laplacian_matrix(self, x):
        """Linearized (Dirichlet) sheaf Laplacian L = delta^T delta at x, (sum_v d_v)^2.

        The matrix form, for spectral diagnostics (eigenvalues, condition number,
        ker L = H^0). It is the Hessian of the squared energy -- the true sheaf
        Laplacian L_F when the maps are linear, and on a fixed ReLU cell the
        Laplacian A_sigma^T A_sigma of that cell's linear piece. For the operator
        that drives the dynamics (the biased nonlinear Laplacian, L(x) = grad E),
        see sheaf_laplacian / energy_gradient.
        """
        delta = self.coboundary_matrix(x)
        return delta.T @ delta

    def __repr__(self):
        vd = self.vertex_dims[0] if self.is_uniform else self.vertex_dims
        ed = self.edge_dims[0] if self.is_uniform else self.edge_dims
        return (f"CellularSheaf(n_vertices={self.graph.n_vertices}, "
                f"n_edges={self.graph.n_edges}, vertex_dim={vd}, edge_dim={ed}, "
                f"hidden_dims={self.hidden_dims})")
