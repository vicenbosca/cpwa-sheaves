"""sheaf.infer: the harmonic extension, pinning, batching, what it leaves untouched."""

import pytest
import torch

from sheaf import CellularSheaf, Graph, L1Potential, RestrictionMap, infer

D = torch.float64


def _identity_path(n):
    sh = CellularSheaf(Graph.path(n), vertex_dim=1, edge_dim=1)
    for maps in (sh.source_maps, sh.target_maps):
        for e in range(n - 1):
            maps[e] = RestrictionMap(1, 1, identity=True)
    return sh


@pytest.mark.parametrize("optimizer", ["gd", "momentum", "adam"])
def test_pinned_ends_give_the_harmonic_extension(optimizer):
    sh = _identity_path(5)
    x0 = torch.tensor([[0.], [99.], [99.], [99.], [8.]], dtype=D)
    r = infer(sh, x0, free=[1, 2, 3], optimizer=optimizer, lr=0.2, steps=3000)
    assert r.x[0].item() == 0.0 and r.x[4].item() == 8.0
    assert r.x[1:4, 0].tolist() == pytest.approx([2.0, 4.0, 6.0], abs=1e-3)


def test_batch_elements_relax_independently():
    sh = _identity_path(3)
    x0 = torch.tensor([[[0.], [9.], [4.]], [[2.], [9.], [8.]]], dtype=D)
    r = infer(sh, x0, free=[1], optimizer="gd", lr=0.3, steps=500)
    assert r.x.shape == (2, 3, 1)
    assert r.x[:, 1, 0].tolist() == pytest.approx([2.0, 5.0], abs=1e-6)
    alone = infer(sh, x0[1], free=[1], optimizer="gd", lr=0.3, steps=500)
    assert torch.equal(r.x[1], alone.x)


def test_stubborn_vertices_stay_put_and_nothing_else_changes():
    torch.manual_seed(0)
    g = Graph(4, [(0, 1), (1, 2), (2, 3)], stubborn=[0, 3])
    sh = CellularSheaf(g, vertex_dim=2, edge_dim=3, hidden_dims=[4])
    sh.source_maps[0].requires_grad_(False)
    params = [p.detach().clone() for p in sh.parameters()]
    flags = [p.requires_grad for p in sh.parameters()]
    x0 = torch.randn(4, 2, dtype=D)
    keep = x0.clone()
    r = infer(sh, x0, optimizer="adam", lr=0.05, steps=200, cost=L1Potential(), record=True)
    assert torch.equal(x0, keep)
    assert torch.equal(r.x[[0, 3]], x0[[0, 3]]) and not torch.equal(r.x[1], x0[1])
    assert all(torch.equal(p, q) for p, q in zip(sh.parameters(), params))
    assert [p.requires_grad for p in sh.parameters()] == flags
    assert len(r.trajectory) == len(r.energies) == 201
    assert torch.equal(r.trajectory[0], x0) and torch.equal(r.trajectory[-1], r.x)
    assert float(r.energies[-1]) == float(sh.energy(r.x, cost=L1Potential()).detach())


def test_list_states_come_back_as_lists():
    sh = _identity_path(3)
    x0 = [torch.tensor([[0.0]], dtype=D), torch.tensor([[5.0]], dtype=D),
          torch.tensor([[2.0]], dtype=D)]
    r = infer(sh, x0, free=[1], optimizer="gd", lr=0.3, steps=300)
    assert isinstance(r.x, list) and r.x[1].item() == pytest.approx(1.0)
