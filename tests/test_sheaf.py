"""Tests for sheaf.sheaf.CellularSheaf.

Includes the analytical gold checks (P_3 / K_2 Laplacians via identity maps) and
explicit-gradient-vs-autograd parity.
"""

import pytest
import torch

from sheaf.graph import Graph
from sheaf.sheaf import CellularSheaf
from sheaf.maps import RestrictionMap
from sheaf.potentials import L1Potential, CrossEntropyLoss


def _set_identity(sheaf):
    """Replace every restriction map with the fixed linear identity F(x) = x."""
    for maps in (sheaf.source_maps, sheaf.target_maps):
        for e in range(len(maps)):
            d = maps[e].out_dim
            assert maps[e].in_dim == d
            maps[e] = RestrictionMap(d, d, identity=True)


# -- construction & validation ---------------------------------------------

def test_uniform_construction():
    g = Graph.complete(4)
    sh = CellularSheaf(g, vertex_dim=2, edge_dim=3, hidden_dims=[5])
    assert sh.is_uniform
    assert len(sh.source_maps) == g.n_edges == 6
    assert sh.source_maps[0].in_dim == 2 and sh.source_maps[0].out_dim == 3


def test_heterogeneous_construction():
    g = Graph.path(3)                                  # edges (0,1),(1,2)
    sh = CellularSheaf(g, vertex_dim=[1, 2, 3], edge_dim=[2, 4], hidden_dims=[4])
    assert not sh.is_uniform
    assert sh.source_maps[0].in_dim == 1 and sh.source_maps[0].out_dim == 2   # u=0, e0
    assert sh.target_maps[0].in_dim == 2                                      # v=1
    assert sh.source_maps[1].in_dim == 2 and sh.source_maps[1].out_dim == 4   # u=1, e1
    assert sh.target_maps[1].in_dim == 3                                      # v=2


def test_dim_validation():
    g = Graph.path(3)
    with pytest.raises(ValueError):
        CellularSheaf(g, vertex_dim=[1, 2], edge_dim=1)     # wrong length
    with pytest.raises(ValueError):
        CellularSheaf(g, vertex_dim=0, edge_dim=1)          # dim < 1


# -- analytical gold: identity maps recover the graph Laplacian -------------

def test_p3_laplacian_is_graph_laplacian():
    sh = CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=1)
    _set_identity(sh)
    x = torch.ones(3, 1, dtype=torch.float64)
    delta = sh.coboundary_matrix(x)
    assert torch.allclose(delta, torch.tensor([[-1., 1., 0.], [0., -1., 1.]], dtype=torch.float64))
    L = sh.laplacian_matrix(x)
    expected = torch.tensor([[1., -1., 0.], [-1., 2., -1.], [0., -1., 1.]], dtype=torch.float64)
    assert torch.allclose(L, expected)
    assert torch.allclose(torch.diagonal(L), torch.tensor([1., 2., 1.], dtype=torch.float64))


def test_k2_laplacian():
    sh = CellularSheaf(Graph.complete(2), vertex_dim=1, edge_dim=1)
    _set_identity(sh)
    x = torch.ones(2, 1, dtype=torch.float64)
    assert torch.allclose(sh.laplacian_matrix(x),
                          torch.tensor([[1., -1.], [-1., 1.]], dtype=torch.float64))


def test_vector_stalk_laplacian_block_structure():
    sh = CellularSheaf(Graph.complete(2), vertex_dim=2, edge_dim=2)
    _set_identity(sh)
    x = torch.ones(2, 2, dtype=torch.float64)
    L = sh.laplacian_matrix(x)                       # (4, 4)
    I = torch.eye(2, dtype=torch.float64)
    expected = torch.cat([torch.cat([I, -I], 1), torch.cat([-I, I], 1)], 0)
    assert torch.allclose(L, expected)


# -- energy -----------------------------------------------------------------

def test_energy_identity_p3():
    sh = CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=1)
    _set_identity(sh)
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    assert sh.energy(x).item() == pytest.approx(1.0)          # 1/2((1-2)^2 + (2-3)^2)
    # for identity (linear) maps, grad E = L x
    L = sh.laplacian_matrix(x)
    g = sh.energy_gradient(x)
    assert torch.allclose(g.squeeze(-1), L @ x.squeeze(-1))


def test_sheaf_laplacian_is_nonlinear_gradient():
    # the nonlinear sheaf Laplacian is the energy gradient, L(x) = grad E(x)
    torch.manual_seed(7)
    sh = CellularSheaf(Graph.complete(3), vertex_dim=2, edge_dim=3, hidden_dims=[5])
    x = torch.randn(3, 2, dtype=torch.float64)
    assert torch.allclose(sh.sheaf_laplacian(x), sh.energy_gradient(x))
    # linear identity + squared cost: L(x) collapses to the matrix action L_F x
    p3 = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(p3)
    xv = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    assert torch.allclose(p3.sheaf_laplacian(xv).squeeze(-1),
                          p3.laplacian_matrix(xv) @ xv.squeeze(-1))


def test_energy_zero_at_agreement():
    sh = CellularSheaf(Graph.cycle(4), vertex_dim=1, edge_dim=1)
    _set_identity(sh)
    x = torch.full((4, 1), 2.0, dtype=torch.float64)          # constant section
    assert sh.energy(x).item() == pytest.approx(0.0, abs=1e-12)


def test_coboundary_shapes():
    sh = CellularSheaf(Graph.complete(3), vertex_dim=2, edge_dim=5, hidden_dims=[4])
    X = torch.randn(6, 3, 2, dtype=torch.float64)
    cob = sh.coboundary(X)
    assert len(cob) == 3 and all(z.shape == (6, 5) for z in cob)


def test_per_edge_energy_shape_and_sum():
    sh = CellularSheaf(Graph.complete(4), vertex_dim=1, edge_dim=1)
    X = torch.randn(2, 4, 1, dtype=torch.float64)
    pe = sh.per_edge_energy(X)
    assert pe.shape == (2, 6)
    assert torch.allclose(pe.sum(-1), sh.energy(X))


# -- data layout ------------------------------------------------------------

def test_batched_energy_matches_per_sample():
    torch.manual_seed(3)
    sh = CellularSheaf(Graph.complete(3), vertex_dim=2, edge_dim=2, hidden_dims=[4])
    X = torch.randn(5, 3, 2, dtype=torch.float64)
    Es = sh.energy(X)
    assert Es.shape == (5,)
    for i in range(5):
        assert torch.allclose(Es[i], sh.energy(X[i]), atol=1e-12)


def test_list_and_dense_agree_uniform():
    torch.manual_seed(4)
    sh = CellularSheaf(Graph.cycle(4), vertex_dim=2, edge_dim=3, hidden_dims=[4])
    X = torch.randn(4, 2, dtype=torch.float64)
    assert torch.allclose(sh.energy(X), sh.energy(list(X.unbind(0))))
    gd = sh.energy_gradient(X)
    gl = sh.energy_gradient(list(X.unbind(0)))
    assert isinstance(gd, torch.Tensor) and gd.shape == (4, 2)
    assert isinstance(gl, list) and torch.allclose(torch.stack(gl, 0), gd)


def test_dense_input_rejected_for_heterogeneous_vertices():
    sh = CellularSheaf(Graph.path(3), vertex_dim=[1, 2, 3], edge_dim=2)
    with pytest.raises(ValueError):
        sh.energy(torch.randn(3, 3, dtype=torch.float64))


def test_dense_input_ok_uniform_vertex_heterogeneous_edge():
    # uniform VERTEX stalks + heterogeneous EDGE stalks: dense (M, n, d_v) is fine
    sh = CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=[2, 3])
    assert not sh.is_uniform and sh._vertex_uniform
    x = torch.randn(4, 3, 1, dtype=torch.float64)
    assert sh.energy(x).shape == (4,)


def test_list_wrong_feature_dim_raises():
    sh = CellularSheaf(Graph.path(3), vertex_dim=[1, 2, 3], edge_dim=2)
    bad = [torch.randn(1, dtype=torch.float64),
           torch.randn(5, dtype=torch.float64),        # vertex 1 should be dim 2
           torch.randn(3, dtype=torch.float64)]
    with pytest.raises(ValueError):
        sh.energy(bad)


def test_float32_input_raises_clear():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    with pytest.raises(TypeError):
        sh.energy(torch.randn(3, 1))                    # float32, not float64


# -- explicit gradient == autograd -----------------------------------------

def test_energy_gradient_matches_autograd_squared():
    torch.manual_seed(0)
    sh = CellularSheaf(Graph.complete(4), vertex_dim=2, edge_dim=3, hidden_dims=[5])
    x = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    sh.energy(x).backward()
    assert torch.allclose(sh.energy_gradient(x.detach()), x.grad, atol=1e-9)


def test_heterogeneous_gradient_matches_autograd():
    torch.manual_seed(2)
    sh = CellularSheaf(Graph.path(3), vertex_dim=[1, 2, 3], edge_dim=[2, 3], hidden_dims=[4])
    xs = [torch.randn(d, dtype=torch.float64, requires_grad=True) for d in (1, 2, 3)]
    sh.energy(xs).backward()
    g_expl = sh.energy_gradient([xv.detach() for xv in xs])
    for ge, xv in zip(g_expl, xs):
        assert torch.allclose(ge, xv.grad, atol=1e-9)


def test_energy_gradient_matches_autograd_l1():
    torch.manual_seed(5)
    sh = CellularSheaf(Graph.complete(3), vertex_dim=1, edge_dim=2, hidden_dims=[4])
    x = (torch.randn(3, 1, dtype=torch.float64) + 3.0).requires_grad_(True)  # leaf, away from kinks
    sh.energy(x, cost=L1Potential()).backward()
    assert torch.allclose(sh.energy_gradient(x.detach(), cost=L1Potential()), x.grad, atol=1e-8)


# -- per-edge costs (different potentials on different edges) ---------------

def _p3_costs_sheaf():
    torch.manual_seed(11)
    sh = CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=2, hidden_dims=[4])
    x = torch.randn(3, 1, dtype=torch.float64) + 3.0
    return sh, x


@pytest.mark.parametrize("uniform_cost", [None, L1Potential()])
def test_per_edge_cost_uniform_matches_single_cost(uniform_cost):
    # a dict and a sequence that name the SAME cost everywhere must reproduce the
    # single-cost path exactly -- energy, per-edge energy, and gradient.
    sh, x = _p3_costs_sheaf()
    n_e = sh.graph.n_edges
    for spec in ({e: uniform_cost for e in range(n_e)}, [uniform_cost] * n_e):
        assert torch.equal(sh.per_edge_energy(x, spec), sh.per_edge_energy(x, uniform_cost))
        assert torch.equal(sh.energy_gradient(x, spec), sh.energy_gradient(x, uniform_cost))


def test_per_edge_cost_mixes_potentials():
    # edge 0 squared, edge 1 L1: the total must be each edge's own cost, and the
    # gradient must equal the sum of two single-cost gradients restricted per edge.
    sh, x = _p3_costs_sheaf()
    l1 = L1Potential()
    mixed = {1: l1}                                    # edge 0 defaults to squared
    per_edge = sh.per_edge_energy(x, mixed)
    assert per_edge[0] == sh.per_edge_energy(x, None)[0]
    assert per_edge[1] == sh.per_edge_energy(x, l1)[1]
    assert sh.energy(x, mixed).item() == pytest.approx(per_edge.sum().item())

    # gradient: edge 0's contribution from the squared run + edge 1's from the L1 run
    g_mixed = sh.energy_gradient(x, mixed)
    xg = x.clone().requires_grad_(True)
    sh.per_edge_energy(xg, mixed).sum().backward()
    assert torch.allclose(g_mixed, xg.grad, atol=1e-10)


def test_per_edge_cross_entropy_gradient_matches_autograd():
    # the supervised output-edge layout: squared on the hidden edge, cross-entropy
    # on the last one, whose target vertex carries the label. The explicit gradient
    # must still match autograd through the maps' Jacobians.
    torch.manual_seed(13)
    sh = CellularSheaf(Graph.path(3), vertex_dim=[2, 5, 3], edge_dim=[5, 3])
    sh.source_maps[1] = RestrictionMap(5, 3, activation="linear")     # logits
    sh.target_maps[1] = RestrictionMap(3, 3, identity=True)           # reads the label
    cost = {1: CrossEntropyLoss("softmax")}

    label = torch.zeros(4, 3, dtype=torch.float64)
    label[torch.arange(4), torch.randint(3, (4,))] = 1.0
    xs = [torch.randn(4, 2, dtype=torch.float64, requires_grad=True),
          torch.randn(4, 5, dtype=torch.float64, requires_grad=True),
          label.clone().requires_grad_(True)]
    sh.energy(xs, cost=cost).sum().backward()

    g_expl = sh.energy_gradient([xv.detach() for xv in xs], cost=cost)
    for ge, xv in zip(g_expl, xs):
        assert torch.allclose(ge, xv.grad, atol=1e-10)


def test_per_edge_cost_validation():
    sh, x = _p3_costs_sheaf()
    with pytest.raises(ValueError, match="edge indices"):
        sh.energy(x, {7: L1Potential()})
    with pytest.raises(ValueError, match="length 2"):
        sh.energy(x, [L1Potential()])
    with pytest.raises(TypeError):
        sh.energy(x, {0: "squared"})
