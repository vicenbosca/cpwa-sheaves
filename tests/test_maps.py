"""sheaf.maps.RestrictionMap: its four forms, the identity, the Jacobian, the initialization."""

import pytest
import torch

from sheaf import RestrictionMap

D = torch.float64


def _layers(F):
    return [(l.weight.detach(), l.bias.detach()) for l in F.layers]


def test_the_four_forms():
    torch.manual_seed(0)
    x = torch.randn(9, 3, dtype=D)
    F = RestrictionMap(3, 2)
    (W, b), = _layers(F)
    assert torch.equal(F(x), torch.relu(x @ W.T + b))
    F = RestrictionMap(3, 2, activation="linear")
    (W, b), = _layers(F)
    assert torch.equal(F(x), x @ W.T + b)
    F = RestrictionMap(3, 2, [4, 5])
    (W0, b0), (W1, b1), (W2, b2) = _layers(F)
    assert torch.equal(F(x), torch.relu(torch.relu(x @ W0.T + b0) @ W1.T + b1) @ W2.T + b2)
    F = RestrictionMap(3, 2, [4], activation="relu")
    (W0, b0), (W1, b1) = _layers(F)
    assert torch.equal(F(x), torch.relu(torch.relu(x @ W0.T + b0) @ W1.T + b1))


def test_the_identity_holds_no_parameters():
    F = RestrictionMap(3, 3, identity=True, scale=2.5)
    x = torch.randn(4, 3, dtype=D)
    assert list(F.parameters()) == [] and torch.equal(F(x), 2.5 * x)
    assert torch.equal(F.jacobian(x), 2.5 * torch.eye(3, dtype=D).expand(4, 3, 3))
    with pytest.raises(ValueError):
        RestrictionMap(3, 2, identity=True)


def test_activation_is_relu_or_linear():
    with pytest.raises(ValueError):
        RestrictionMap(2, 2, activation="sigmoid")


@pytest.mark.parametrize("hidden, activation", [((), "relu"), ((), "linear"), ([6, 5], "linear"),
                                                ([6], "relu")])
def test_jacobian_is_autograds(hidden, activation):
    torch.manual_seed(1)
    F = RestrictionMap(3, 4, hidden, activation=activation)
    x = torch.randn(7, 3, dtype=D)
    out, J = F.forward_jacobian(x)
    auto = torch.stack([torch.autograd.functional.jacobian(F, xi) for xi in x])
    assert torch.equal(out, F(x)) and torch.allclose(J, auto, atol=1e-14)
    assert not J.requires_grad


def test_initialization():
    torch.manual_seed(2)
    F = RestrictionMap(40, 30, [50])
    hidden, out = F.layers
    assert (hidden.bias.abs() <= 1 / 40 ** 0.5).all() and (hidden.bias != 0).all()
    assert abs(float(hidden.weight.detach().std()) - (2 / 40) ** 0.5) < 0.02          # He
    assert (out.bias == 0).all()
    assert abs(float(out.weight.detach().std()) - (2 / 80) ** 0.5) < 0.02             # Xavier
