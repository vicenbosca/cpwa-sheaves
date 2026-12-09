"""sheaf.network: the layered sheaf of a ReLU network, its relaxation and its training."""

import pytest
import torch

from sheaf import CrossEntropyLoss, infer
from sheaf.network import (backprop_curve, bce, feedforward_sheaf, forward, mse, relax,
                           supervised_state, train_curve)

D = torch.float64


def _data(n_in=3, n_out=1, n_train=8, n_test=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(n, d, generator=g, dtype=D)
                 for n, d in ((n_train, n_in), (n_train, n_out), (n_test, n_in), (n_test, n_out)))


def test_the_construction():
    torch.manual_seed(0)
    sh = feedforward_sheaf([3, 5, 4, 2])
    assert sh.graph.edges == ((0, 1), (1, 2), (2, 3)) and sh.graph.free_vertices == (1, 2)
    assert [F.activation for F in sh.source_maps] == ["relu", "relu", "linear"]
    assert all(F.is_identity for F in sh.target_maps)
    assert sum(p.numel() for p in sh.parameters()) == 3 * 5 + 5 + 5 * 4 + 4 + 4 * 2 + 2
    with pytest.raises(ValueError):
        feedforward_sheaf([3, 1])


def test_forward_is_the_composed_network():
    torch.manual_seed(0)
    sh = feedforward_sheaf([3, 5, 1])
    (W0, b0), (W1, b1) = [(F.layers[0].weight.detach(), F.layers[0].bias.detach())
                          for F in sh.source_maps]
    X = torch.randn(7, 3, dtype=D)
    assert torch.equal(forward(sh, X), torch.relu(X @ W0.T + b0) @ W1.T + b1)


@pytest.mark.parametrize("dims", [[3, 5, 1], [3, 5, 4, 1]])
def test_relaxation_reaches_the_forward_pass(dims):
    torch.manual_seed(0)
    sh = feedforward_sheaf(dims)
    X = torch.randn(6, dims[0], dtype=D)
    r = relax(sh, X, steps=40000, tol=1e-30)
    assert float(r.energies[-1]) < 1e-20
    h = X
    for v in range(1, len(dims)):
        h = sh.source_maps[v - 1](h).detach()
        assert (r.x[v] - h).abs().max() < 1e-10


def test_relax_passes_its_step_to_infer():
    torch.manual_seed(3)
    sh = feedforward_sheaf([3, 5, 1])
    X = torch.randn(5, 3, dtype=D)
    a = relax(sh, X, optimizer="gd", step=0.05, steps=50, tol=None)
    b = infer(sh, supervised_state(sh, X), free=[1, 2], optimizer="gd", lr=0.05, steps=50)
    assert all(torch.equal(p, q) for p, q in zip(a.x, b.x))


def test_relaxed_training_energy_is_the_error_over_one_plus_the_output_gain():
    """One hidden layer, scalar output: min_h V = 1/2 (y - f(x))^2 / (1 + ||W_1||^2)."""
    torch.manual_seed(1)
    sh = feedforward_sheaf([3, 6, 1])
    X, Y = torch.randn(5, 3, dtype=D), torch.randn(5, 1, dtype=D)
    gain = float((sh.source_maps[1].layers[0].weight.detach() ** 2).sum())
    r = infer(sh, supervised_state(sh, X, Y), free=[1], optimizer="momentum", lr=0.05,
              steps=200000, tol=1e-30)
    want = 0.5 * ((Y - forward(sh, X).detach()) ** 2).sum(-1) / (1 + gain)
    assert torch.allclose(sh.energy(r.x).detach(), want, atol=1e-12, rtol=1e-10)


def test_supervised_state_and_losses():
    torch.manual_seed(0)
    sh = feedforward_sheaf([2, 4, 3, 1])
    X = torch.randn(6, 2, dtype=D)
    state = supervised_state(sh, X)
    assert [s.shape for s in state] == [(6, 2), (6, 4), (6, 3), (6, 1)]
    assert state[0] is X and all((s == 0).all() for s in state[1:])
    z, y = torch.tensor([[0.3], [-2.0]], dtype=D), torch.tensor([[1.0], [0.0]], dtype=D)
    assert torch.allclose(bce(z, y), torch.nn.functional.binary_cross_entropy_with_logits(z, y))
    assert float(mse(z, y)) == pytest.approx((0.7 ** 2 + 2.0 ** 2) / 2)


def test_train_curve():
    data = _data()
    kw = dict(hidden_lr=0.5 * 8, map_optimizer="adam", map_lr=0.01, seed=4, every=10)
    sh, hist = train_curve([3, 6, 1], 100, data, **kw, val=(data[2], data[3]))
    assert hist["step"] == list(range(0, 101, 10))
    assert hist["train"][-1] < hist["train"][0]
    assert hist["train"][-1] == pytest.approx(float(mse(forward(sh, data[0]), data[1]).detach()))
    assert hist["val"] == hist["test"]
    again = train_curve([3, 6, 1], 100, data, **kw)[1]
    assert again["train"] == hist["train"] and "val" not in again


def test_train_curve_with_a_cross_entropy_output_edge():
    X = torch.randn(40, 2, generator=torch.Generator().manual_seed(1), dtype=D)
    Y = (X[:, :1] > 0).to(D)
    _, hist = train_curve([2, 6, 1], 300, (X, Y, X, Y), hidden_lr=0.5 * 40, map_optimizer="adam",
                          map_lr=0.01, cost={1: CrossEntropyLoss("sigmoid")}, loss=bce, every=50)
    assert hist["train"][-1] < 0.5 * hist["train"][0]


def test_backprop_curve_starts_from_train_curves_weights():
    data = _data()
    kw = dict(hidden_lr=4.0, map_optimizer="gd", map_lr=0.0, seed=9, every=5)
    _, joint = train_curve([3, 6, 1], 5, data, **kw)
    sh, bp = backprop_curve([3, 6, 1], 200, data, lr=0.01, seed=9, every=50)
    assert bp["train"][0] == joint["train"][0] and bp["test"][0] == joint["test"][0]
    assert bp["train"][-1] < bp["train"][0] and bp["step"] == [0, 50, 100, 150, 200]
