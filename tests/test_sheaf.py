"""sheaf.sheaf.CellularSheaf: the Laplacian against the graph Laplacian, the explicit
gradient against autograd."""

import pytest
import torch

from sheaf import CellularSheaf, CrossEntropyLoss, Graph, L1Potential, RestrictionMap

D = torch.float64


def _identity_maps(sheaf):
    for maps in (sheaf.source_maps, sheaf.target_maps):
        for e, F in enumerate(maps):
            maps[e] = RestrictionMap(F.out_dim, F.out_dim, identity=True)
    return sheaf


def test_identity_maps_give_the_graph_laplacian():
    sh = _identity_maps(CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=1))
    x = torch.tensor([[1.0], [2.0], [4.0]], dtype=D)
    assert torch.equal(sh.coboundary_matrix(x), torch.tensor([[-1., 1., 0.], [0., -1., 1.]], dtype=D))
    L = sh.laplacian_matrix(x)
    assert torch.equal(L, torch.tensor([[1., -1., 0.], [-1., 2., -1.], [0., -1., 1.]], dtype=D))
    assert float(sh.energy(x)) == 2.5                   # 1/2 (1 + 4)
    assert torch.equal(sh.energy_gradient(x).squeeze(-1), L @ x.squeeze(-1))
    assert torch.equal(torch.cat(sh.coboundary(x)), torch.tensor([1.0, 2.0], dtype=D))


def test_vector_stalks_give_identity_blocks():
    sh = _identity_maps(CellularSheaf(Graph(2, [(0, 1)]), vertex_dim=2, edge_dim=2))
    I = torch.eye(2, dtype=D)
    assert torch.equal(sh.laplacian_matrix(torch.ones(2, 2, dtype=D)),
                       torch.cat([torch.cat([I, -I], 1), torch.cat([-I, I], 1)]))


def _autograd(sh, xs, cost=None):
    xs = [x.clone().requires_grad_(True) for x in xs]
    sh.energy(xs, cost=cost).sum().backward()
    return [x.grad for x in xs]


@pytest.mark.parametrize("cost", [None, L1Potential(), {1: L1Potential()}])
def test_energy_gradient_is_autograds(cost):
    torch.manual_seed(0)
    g = Graph(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    sh = CellularSheaf(g, vertex_dim=[1, 2, 3, 2], edge_dim=[2, 3, 1, 2, 4], hidden_dims=[5])
    xs = [torch.randn(6, d, dtype=D) for d in sh.vertex_dims]
    for a, b in zip(sh.energy_gradient(xs, cost=cost), _autograd(sh, xs, cost)):
        assert torch.allclose(a, b, atol=1e-13)


def test_energy_gradient_with_a_cross_entropy_edge():
    torch.manual_seed(1)
    sh = CellularSheaf(Graph.path(3), vertex_dim=[2, 4, 3], edge_dim=[4, 3])
    sh.source_maps[1] = RestrictionMap(4, 3, activation="linear")
    sh.target_maps[1] = RestrictionMap(3, 3, identity=True)
    labels = torch.eye(3, dtype=D)[torch.tensor([0, 2, 1, 1, 0])]
    xs = [torch.randn(5, 2, dtype=D), torch.randn(5, 4, dtype=D), labels]
    cost = {1: CrossEntropyLoss("softmax")}
    for a, b in zip(sh.energy_gradient(xs, cost=cost), _autograd(sh, xs, cost)):
        assert torch.allclose(a, b, atol=1e-13)


def test_batches_and_dense_states():
    torch.manual_seed(2)
    sh = CellularSheaf(Graph.cycle(4), vertex_dim=2, edge_dim=3, hidden_dims=[4])
    x = torch.randn(5, 4, 2, dtype=D)
    E = sh.energy(x)
    assert E.shape == (5,)
    assert torch.allclose(E, torch.stack([sh.energy(xi) for xi in x]))
    assert torch.equal(E, sh.energy(list(x.unbind(-2))))
    assert sh.energy_gradient(x).shape == x.shape


def test_stalk_dimensions_are_checked():
    with pytest.raises(ValueError):
        CellularSheaf(Graph.path(3), vertex_dim=[1, 2], edge_dim=1)
