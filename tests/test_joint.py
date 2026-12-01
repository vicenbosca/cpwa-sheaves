"""Tests for sheaf.joint: train_joint."""

import pytest
import torch

from sheaf.graph import Graph
from sheaf.sheaf import CellularSheaf
from sheaf.joint import train_joint, JointTrainResult


def _hidden_sheaf(seed=0):
    """0,1 = data (stubborn); 2 = hidden (free), joined to both data vertices."""
    torch.manual_seed(seed)
    g = Graph(3, [(0, 2), (1, 2)], stubborn=[0, 1])
    return CellularSheaf(g, vertex_dim=1, edge_dim=4, hidden_dims=[8])


# -- train_joint ------------------------------------------------------------

def test_train_joint_reduces_energy_and_returns_codes():
    sh = _hidden_sheaf()
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)   # (M=2, n=3, 1)
    res = train_joint(sh, patterns, inner_steps=5, outer_steps=500,
                      hidden_lr=0.05, map_lr=0.02)
    assert isinstance(res, JointTrainResult)
    assert res.energies[-1].item() < res.energies[0].item()
    assert len(res.codes) == 1                       # one hidden vertex
    assert res.codes[0].shape == (2, 1)              # (M, d_v)


def test_train_joint_storage_reaches_zero():
    """Storage drives the reduced energy min_hidden E to ~0, not merely down.

    Fixed seed 0 reliably reaches machine zero (~1e-18); the claim is
    seed-sensitive (flat CPWA cells can strand it), so we pin it on that seed.
    """
    sh = _hidden_sheaf(seed=0)
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)
    res = train_joint(sh, patterns, inner_steps=5, outer_steps=500,
                      hidden_lr=0.05, map_lr=0.02)
    assert res.energies[-1].item() < 1e-6


def test_train_joint_interleaved_inner_steps_1():
    sh = _hidden_sheaf(seed=1)
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[-1.], [1.], [0.]]], dtype=torch.float64)
    res = train_joint(sh, patterns, inner_steps=1, outer_steps=400,
                      hidden_lr=0.05, map_lr=0.02)
    assert res.energies[-1].item() < res.energies[0].item()


# -- init_codes: where the hidden codes start -------------------------------

def test_init_codes_are_the_exact_starting_point():
    sh = _hidden_sheaf(seed=2)
    patterns = torch.zeros(2, 3, 1, dtype=torch.float64)
    start = [torch.tensor([[0.3], [-0.7]], dtype=torch.float64)]
    res = train_joint(sh, patterns, outer_steps=0, init_codes=start)
    assert torch.equal(res.codes[0], start[0])
    assert start[0].requires_grad is False           # the caller's tensor is untouched


def test_init_codes_chunked_run_matches_one_long_run():
    """Splitting a run into chunks with init_codes reproduces it step for step.

    The map optimizer is plain gd so it carries no state across the split; only
    the codes have to be handed over, which is exactly what init_codes does.
    """
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)
    kw = dict(inner_steps=1, hidden_optimizer="gd", hidden_lr=0.05,
              map_optimizer="gd", map_lr=0.02)

    sh_long = _hidden_sheaf(seed=3)          # builds the maps; seeds the RNG itself
    torch.manual_seed(9)                     # so seed the CODE draw after it
    long_run = train_joint(sh_long, patterns, outer_steps=60, **kw)

    sh = _hidden_sheaf(seed=3)
    torch.manual_seed(9)
    first = train_joint(sh, patterns, outer_steps=30, **kw)
    second = train_joint(sh, patterns, outer_steps=30, init_codes=first.codes, **kw)

    assert torch.allclose(second.codes[0], long_run.codes[0], atol=1e-12)
    assert second.energies[-1].item() == pytest.approx(long_run.energies[-1].item(), abs=1e-12)


def test_init_codes_validation():
    sh = _hidden_sheaf()
    patterns = torch.zeros(2, 3, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="one entry per free vertex"):
        train_joint(sh, patterns, outer_steps=1, init_codes=[])
    with pytest.raises(ValueError, match="expected shape"):
        train_joint(sh, patterns, outer_steps=1,
                    init_codes=[torch.zeros(5, 1, dtype=torch.float64)])


# -- per-timescale optimizer hyperparameters --------------------------------

def test_joint_hparams_are_per_timescale():
    """momentum=0 makes the momentum flow gd, so a run with it on BOTH timescales
    must match a plain-gd run, and one with it on only the slow side must not."""
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)
    base = dict(inner_steps=1, outer_steps=40, hidden_lr=0.05, map_lr=0.02)

    def run(**kw):
        sh = _hidden_sheaf(seed=4)
        torch.manual_seed(7)
        return train_joint(sh, patterns, **base, **kw).energies

    gd = run(hidden_optimizer="gd", map_optimizer="gd")
    flat = run(hidden_optimizer="momentum", hidden_hparams={"momentum": 0.0},
               map_optimizer="momentum", map_hparams={"momentum": 0.0})
    slow_only = run(hidden_optimizer="gd",
                    map_optimizer="momentum", map_hparams={"momentum": 0.9})
    assert torch.allclose(flat, gd, atol=1e-12)
    assert not torch.allclose(slow_only, gd, atol=1e-8)


def test_joint_rejects_wrong_optimizer_hparam():
    sh = _hidden_sheaf()
    patterns = torch.zeros(2, 3, 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="takes no"):
        train_joint(sh, patterns, outer_steps=1,
                    map_optimizer="adam", map_hparams={"momentum": 0.9})


def test_train_joint_record_samples_the_run():
    """`record` is how a held-out metric gets sampled DURING a run.

    The alternative -- splitting the run into pieces and measuring between them --
    rebuilds the optimizers at every boundary and throws away their state, so for
    anything but plain gd it measures a different trajectory than it reports.
    """
    sh = _hidden_sheaf(seed=6)
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)
    res = train_joint(sh, patterns, inner_steps=1, outer_steps=25,
                      hidden_lr=0.05, map_lr=0.02,
                      record=lambda: sh.source_maps[0].layers[0].weight.detach().norm().item())
    assert len(res.trajectory) == 26                  # initial state, then one per step
    assert res.trajectory[0] != res.trajectory[-1]    # the maps did move
    assert train_joint(sh, patterns, outer_steps=3).trajectory == []   # off by default


def test_train_joint_requires_hidden_vertices():
    sh = CellularSheaf(Graph.complete(2), 1, 2)      # no free vertices
    with pytest.raises(ValueError):
        train_joint(sh, torch.randn(2, 2, 1, dtype=torch.float64))


def test_train_joint_requires_data_vertices():
    g = Graph(2, [(0, 1)])                            # all free (no stubborn)
    sh = CellularSheaf(g, 1, 2)
    with pytest.raises(ValueError):
        train_joint(sh, torch.randn(2, 2, 1, dtype=torch.float64))


def test_train_joint_all_frozen_raises():
    sh = _hidden_sheaf()
    for p in sh.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError):
        train_joint(sh, torch.zeros(2, 3, 1, dtype=torch.float64))



def test_train_joint_map_weight_decay():
    sh = _hidden_sheaf(seed=6)
    patterns = torch.tensor([[[1.], [1.], [0.]],
                             [[1.], [-1.], [0.]]], dtype=torch.float64)
    res = train_joint(sh, patterns, inner_steps=5, outer_steps=300,
                      hidden_lr=0.05, map_lr=0.02, map_weight_decay=1e-3)
    assert res.energies[-1].item() < res.energies[0].item()



# -- update rule and the map-step hook ----------------------------------------

def _joint_sheaf(seed=0):
    torch.manual_seed(seed)
    sh = CellularSheaf(Graph.path(3, stubborn=[0, 2]), vertex_dim=2, edge_dim=2, hidden_dims=[3])
    pats = torch.randn(5, 3, 2, dtype=torch.float64)
    return sh, pats


def test_simultaneous_takes_both_gradients_at_the_same_state():
    sh, pats = _joint_sheaf()
    codes0 = [torch.randn(5, 2, dtype=torch.float64)]
    params0 = [p.detach().clone() for p in sh.parameters()]
    xs = [pats[:, 0], codes0[0].clone().requires_grad_(True), pats[:, 2]]
    sh.energy(xs).mean().backward()
    want_code = codes0[0] - 0.1 * xs[1].grad
    want_params = [p0 - 0.05 * p.grad for p0, p in zip(params0, sh.parameters())]
    for p in sh.parameters():
        p.grad = None
    res = train_joint(sh, pats, inner_steps=1, outer_steps=1, hidden_optimizer="gd",
                      hidden_lr=0.1, map_optimizer="gd", map_lr=0.05, init_codes=codes0,
                      update="simultaneous")
    assert torch.allclose(res.codes[0], want_code, atol=1e-15)
    for p, w in zip(sh.parameters(), want_params):
        assert torch.allclose(p.detach(), w, atol=1e-15)


def test_simultaneous_needs_one_inner_step():
    sh, pats = _joint_sheaf()
    with pytest.raises(ValueError):
        train_joint(sh, pats, inner_steps=2, outer_steps=1, update="simultaneous")
    with pytest.raises(ValueError):
        train_joint(sh, pats, outer_steps=1, update="jacobi")


def test_map_step_hook_sees_every_step_and_changes_nothing():
    kw = dict(inner_steps=2, outer_steps=7, hidden_optimizer="gd", hidden_lr=0.1,
              map_optimizer="adam", map_lr=0.01)
    sh, pats = _joint_sheaf()
    plain = train_joint(sh, pats, **kw).energies
    calls = []
    sh, pats = _joint_sheaf()
    hooked = train_joint(sh, pats, **kw,
                         before_map_step=lambda s, c: calls.append((s is sh, len(c)))).energies
    assert torch.equal(plain, hooked)
    assert calls == [(True, 1)] * 7
