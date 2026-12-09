"""sheaf.potentials: values and gradients against autograd, the cross-entropy forms."""

import pytest
import torch

from sheaf import CrossEntropyLoss, DiscrepancyLoss, L1Potential, SquaredPotential
from sheaf.potentials import as_edge_loss

D = torch.float64


def test_values():
    z = torch.tensor([[3.0, -4.0], [0.0, 1.0]], dtype=D)
    assert torch.equal(SquaredPotential().energy(z), torch.tensor([12.5, 0.5], dtype=D))
    assert torch.equal(L1Potential().energy(z), torch.tensor([7.0, 1.0], dtype=D))
    assert torch.equal(L1Potential().grad(z), torch.tensor([[1., -1.], [0., 1.]], dtype=D))


@pytest.mark.parametrize("loss", [DiscrepancyLoss(SquaredPotential()), DiscrepancyLoss(L1Potential()),
                                  CrossEntropyLoss("softmax"), CrossEntropyLoss("sigmoid")])
def test_gradients_are_autograds(loss):
    torch.manual_seed(0)
    zu = torch.randn(5, 3, dtype=D, requires_grad=True)
    zv = torch.rand(5, 3, dtype=D, requires_grad=True)
    loss.energy(zu, zv).sum().backward()
    assert torch.allclose(loss.grad_u(zu, zv), zu.grad, atol=1e-14)
    assert torch.allclose(loss.grad_v(zu, zv), zv.grad, atol=1e-14)


def test_discrepancy_prices_target_minus_source():
    zu, zv = torch.tensor([[1.0, 2.0]], dtype=D), torch.tensor([[4.0, 0.0]], dtype=D)
    assert torch.equal(DiscrepancyLoss(L1Potential()).energy(zu, zv), torch.tensor([5.0], dtype=D))
    assert torch.equal(DiscrepancyLoss(SquaredPotential()).grad_v(zu, zv), zv - zu)


def test_cross_entropy_forms():
    torch.manual_seed(1)
    z = torch.randn(6, 4, dtype=D)
    label = torch.eye(4, dtype=D)[torch.tensor([0, 1, 2, 3, 0, 1])]
    softmax = CrossEntropyLoss("softmax")
    assert torch.allclose(softmax.energy(z, label),
                          torch.nn.functional.cross_entropy(z, label.argmax(-1), reduction="none"))
    assert torch.allclose(softmax.grad_u(z, label), torch.softmax(z, -1) - label)
    s, y = z[:, :1], label[:, :1]                      # two classes: logits (s, 0)
    two = torch.cat([y, 1 - y], -1)
    assert torch.allclose(CrossEntropyLoss("sigmoid").energy(s, y),
                          softmax.energy(torch.cat([s, torch.zeros_like(s)], -1), two))
    assert torch.allclose(CrossEntropyLoss("sigmoid").grad_v(s, y), -s)


def test_as_edge_loss():
    ce = CrossEntropyLoss()
    assert as_edge_loss(ce) is ce
    assert isinstance(as_edge_loss(L1Potential()), DiscrepancyLoss)
    with pytest.raises(TypeError):
        as_edge_loss("squared")
