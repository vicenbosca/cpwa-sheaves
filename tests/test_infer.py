"""Tests for sheaf.infer: relaxation, pinning, euler vs autograd, batching."""

import pytest
import torch

from sheaf.graph import Graph
from sheaf.sheaf import CellularSheaf
from sheaf.maps import RestrictionMap
from sheaf.potentials import L1Potential
from sheaf.infer import infer, InferResult


def _set_identity(sheaf):
    for maps in (sheaf.source_maps, sheaf.target_maps):
        for e in range(len(maps)):
            d = maps[e].out_dim
            maps[e] = RestrictionMap(d, d, identity=True)


# -- energy reduction across all modes -------------------------------------

@pytest.mark.parametrize("opt", ["gd", "momentum", "rmsprop", "adam", "euler"])
def test_infer_reduces_energy(opt):
    torch.manual_seed(0)
    sh = CellularSheaf(Graph.complete(4), vertex_dim=1, edge_dim=2, hidden_dims=[6])
    x0 = torch.randn(4, 1, dtype=torch.float64)
    res = infer(sh, x0, optimizer=opt, lr=0.05, steps=300)
    assert isinstance(res, InferResult)
    assert res.energies[-1].item() < sh.energy(x0).item()


# -- analytical: identity P_3, pin endpoints, free middle -> average --------

def test_infer_averages_free_middle():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [10.], [4.]], dtype=torch.float64)   # middle is wrong
    res = infer(sh, x0, free=[1], optimizer="gd", lr=0.3, steps=500)
    assert res.x[0].item() == 0.0 and res.x[2].item() == 4.0      # pinned unchanged
    assert res.x[1].item() == pytest.approx(2.0, abs=1e-3)        # (0 + 4) / 2


def test_infer_harmonic_interpolation_p5():
    # identity P_5, pin both endpoints -> interior settles to the exact linear
    # interpolant (the harmonic extension), not just an average of two neighbours.
    sh = CellularSheaf(Graph.path(5), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [99.], [99.], [99.], [8.]], dtype=torch.float64)
    for opt in ("gd", "euler", "adam"):
        res = infer(sh, x0, free=[1, 2, 3], optimizer=opt, lr=0.2, steps=3000)
        assert res.x[0].item() == 0.0 and res.x[4].item() == 8.0        # pinned
        interior = [res.x[i].item() for i in (1, 2, 3)]
        assert interior == pytest.approx([2.0, 4.0, 6.0], abs=1e-3)      # linear interp


def test_euler_matches_gd_fixed_point():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [9.], [3.]], dtype=torch.float64)
    xe = infer(sh, x0, free=[1], optimizer="euler", lr=0.3, steps=500).x
    xg = infer(sh, x0, free=[1], optimizer="gd", lr=0.3, steps=500).x
    assert torch.allclose(xe[1], xg[1], atol=1e-4)
    assert xe[1].item() == pytest.approx(1.5, abs=1e-3)           # (0 + 3) / 2


def test_euler_matches_gd_step_for_step_on_relu_maps():
    """'euler' is gradient descent by a different code path -- not merely a method
    with the same fixed point.

    It steps the EXPLICIT energy gradient and 'gd' steps autograd's, so agreement
    here is also the end-to-end check that the two gradients match: through the
    ReLU maps' hand-assembled Jacobians, on a heterogeneous sheaf, at every step
    rather than only in the limit.

    Not bit-for-bit -- the two sum the same terms in different orders, so they
    part at the last bits. What the test pins is that the gap stays at float64
    round-off for 300 steps instead of compounding, which is what would happen if
    the explicit Jacobian were wrong anywhere along the ReLU cells the trajectory
    crosses.
    """
    torch.manual_seed(0)
    sh = CellularSheaf(Graph.path(4), vertex_dim=[2, 5, 3, 1], edge_dim=[5, 3, 1])
    x0 = [torch.randn(6, d, dtype=torch.float64) for d in (2, 5, 3, 1)]
    kw = dict(free=[1, 2, 3], lr=0.05, steps=300, record=True)
    te = infer(sh, x0, optimizer="euler", **kw).trajectory
    tg = infer(sh, x0, optimizer="gd", **kw).trajectory
    assert len(te) == len(tg) == 301
    worst = max((ve - vg).abs().max().item()
                for se, sg in zip(te, tg) for ve, vg in zip(se, sg))
    assert worst < 1e-12, f"euler and gd parted by {worst:.3e}"


# -- optimizer hyperparameters ---------------------------------------------

def test_infer_forwards_hparams():
    torch.manual_seed(0)
    sh = CellularSheaf(Graph.path(3), vertex_dim=1, edge_dim=2, hidden_dims=[4])
    x0 = torch.randn(3, 1, dtype=torch.float64)
    kw = dict(free=[1], lr=0.05, steps=50)
    # momentum=0 degenerates the momentum flow to plain gd; 0.9 does not
    assert torch.allclose(infer(sh, x0, optimizer="momentum", momentum=0.0, **kw).energies,
                          infer(sh, x0, optimizer="gd", **kw).energies)
    assert not torch.allclose(infer(sh, x0, optimizer="momentum", momentum=0.9, **kw).energies,
                              infer(sh, x0, optimizer="gd", **kw).energies)


def test_infer_euler_rejects_hparams():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.zeros(3, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="no optimizer"):
        infer(sh, x0, free=[1], optimizer="euler", momentum=0.9)


def test_infer_rejects_wrong_optimizer_hparam():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.zeros(3, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="takes no"):
        infer(sh, x0, free=[1], optimizer="adam", momentum=0.9)


def test_infer_batched_independent():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    X0 = torch.tensor([[[0.], [9.], [4.]],
                       [[2.], [9.], [8.]]], dtype=torch.float64)  # (M=2, n=3, 1)
    res = infer(sh, X0, free=[1], optimizer="gd", lr=0.3, steps=500)
    assert res.x.shape == (2, 3, 1)
    assert res.x[0, 1].item() == pytest.approx(2.0, abs=1e-3)     # (0 + 4) / 2
    assert res.x[1, 1].item() == pytest.approx(5.0, abs=1e-3)     # (2 + 8) / 2


# -- non-default cost -------------------------------------------------------

@pytest.mark.parametrize("cost", [L1Potential()])
def test_infer_energy_trace_uses_given_cost(cost):
    # energies[-1] is that cost's energy of the settled state (not the Squared one).
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [99.], [4.]], dtype=torch.float64)
    res = infer(sh, x0, free=[1], optimizer="gd", lr=0.1, steps=500, cost=cost)
    assert res.energies[-1].item() == pytest.approx(sh.energy(res.x, cost=cost).item(), abs=1e-9)
    assert res.energies[-1].item() < sh.energy(x0, cost=cost).item()   # reduced it


# -- pinning ----------------------------------------------------------------

def test_infer_holds_stubborn_from_graph():
    torch.manual_seed(1)
    g = Graph.complete(4, stubborn=[0, 1])
    sh = CellularSheaf(g, vertex_dim=1, edge_dim=2, hidden_dims=[4])
    x0 = torch.randn(4, 1, dtype=torch.float64)
    res = infer(sh, x0, optimizer="adam", lr=0.05, steps=100)
    assert torch.equal(res.x[0], x0[0]) and torch.equal(res.x[1], x0[1])   # pinned
    assert not torch.equal(res.x[2], x0[2])                                # free moved


def test_infer_all_pinned_returns_unchanged():
    sh = CellularSheaf(Graph.path(3), 1, 1, hidden_dims=[4])
    x0 = torch.randn(3, 1, dtype=torch.float64)
    res = infer(sh, x0, free=[], optimizer="adam", steps=50)
    assert torch.equal(res.x, x0)
    assert res.steps == 0
    # energies invariant still holds: energies[-1] is the (unchanged) settled energy
    assert res.energies.shape == (1,)
    assert res.energies[-1].item() == pytest.approx(sh.energy(x0).item())


def test_free_out_of_range_raises():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    with pytest.raises(ValueError):
        infer(sh, torch.randn(3, 1, dtype=torch.float64), free=[5])


def test_free_rejects_non_integer():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    with pytest.raises(ValueError):
        infer(sh, torch.randn(3, 1, dtype=torch.float64), free=[1.5])   # not silently dropped


def test_free_coerces_integer_valued():
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [9.], [3.]], dtype=torch.float64)
    r = infer(sh, x0, free=[1.0], optimizer="gd", lr=0.3, steps=200)     # 1.0 -> vertex 1
    assert r.x[1].item() == pytest.approx(1.5, abs=1e-3)


def test_energies_last_equals_settled_energy():
    # the fix: energies[-1] == energy(result.x) for every optimizer (incl. euler)
    sh = CellularSheaf(Graph.path(3), 1, 1)
    _set_identity(sh)
    x0 = torch.tensor([[0.], [9.], [3.]], dtype=torch.float64)
    for opt in ("gd", "momentum", "rmsprop", "adam", "euler"):
        res = infer(sh, x0, free=[1], optimizer=opt, lr=0.2, steps=200)
        assert res.energies[-1].item() == pytest.approx(sh.energy(res.x).item(), abs=1e-6)


# -- hygiene: no mutation of input or maps ---------------------------------

def test_infer_does_not_mutate_input():
    sh = CellularSheaf(Graph.path(3), 1, 1, hidden_dims=[4])
    x0 = torch.randn(3, 1, dtype=torch.float64)
    x0_copy = x0.clone()
    infer(sh, x0, optimizer="adam", steps=50)
    assert torch.equal(x0, x0_copy)


def test_infer_does_not_change_maps_and_restores_grad():
    torch.manual_seed(0)
    sh = CellularSheaf(Graph.complete(3), 1, 2, hidden_dims=[4])
    before = [p.detach().clone() for p in sh.parameters()]
    infer(sh, torch.randn(3, 1, dtype=torch.float64), optimizer="adam", steps=50)
    after = [p.detach().clone() for p in sh.parameters()]
    assert all(torch.equal(b, a) for b, a in zip(before, after))     # maps unchanged
    assert all(p.requires_grad for p in sh.parameters())             # grad restored


# -- trajectory & list I/O --------------------------------------------------

def test_infer_record_trajectory():
    sh = CellularSheaf(Graph.path(3), 1, 1, hidden_dims=[4])
    x0 = torch.randn(3, 1, dtype=torch.float64)
    res = infer(sh, x0, optimizer="gd", lr=0.05, steps=10, record=True)
    assert len(res.trajectory) == 11                                 # initial + 10
    assert res.trajectory[0].shape == (3, 1)


def test_infer_list_io():
    sh = CellularSheaf(Graph.path(3), vertex_dim=[1, 2, 1], edge_dim=2, hidden_dims=[4])
    xs0 = [torch.randn(d, dtype=torch.float64) for d in (1, 2, 1)]
    res = infer(sh, xs0, free=[1], optimizer="adam", lr=0.05, steps=50)
    assert isinstance(res.x, list) and len(res.x) == 3
    assert torch.equal(res.x[0], xs0[0]) and torch.equal(res.x[2], xs0[2])   # pinned
