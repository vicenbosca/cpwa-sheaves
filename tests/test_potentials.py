"""Tests for sheaf.potentials: values, stalk-axis reduction, grad-vs-autograd."""

import pytest
import torch

from sheaf.potentials import (
    SquaredPotential, L1Potential, ZeroPotential,
    DiscrepancyLoss, CrossEntropyLoss,
    ActivatedSquaredLoss, SQUARED, as_edge_loss,
)


def _rand(*shape):
    return torch.randn(*shape, dtype=torch.float64)


# -- discrepancy potentials: values ----------------------------------------

def test_squared_values():
    z = torch.tensor([3.0, 4.0], dtype=torch.float64)
    assert SquaredPotential().energy(z).item() == pytest.approx(12.5)      # 1/2 (9+16)
    assert torch.equal(SquaredPotential().grad(z), z)


def test_l1_values():
    z = torch.tensor([3.0, -4.0], dtype=torch.float64)
    assert L1Potential().energy(z).item() == pytest.approx(7.0)
    assert torch.equal(L1Potential().grad(z), torch.tensor([1.0, -1.0], dtype=torch.float64))


def test_zero_potential_is_identically_zero():
    z = _rand(4, 3)
    assert torch.equal(ZeroPotential().energy(z), torch.zeros(4, dtype=torch.float64))
    assert torch.equal(ZeroPotential().grad(z), torch.zeros_like(z))


# -- stalk-axis reduction / shapes -----------------------------------------

@pytest.mark.parametrize("pot", [SquaredPotential(), L1Potential(), ZeroPotential()])
def test_reduction_shapes(pot):
    z = _rand(5, 4, 3)                          # (batch..., k=3)
    assert pot.energy(z).shape == (5, 4)        # stalk axis reduced
    assert pot.grad(z).shape == (5, 4, 3)       # same shape as z


# -- grad matches autograd of energy ---------------------------------------

@pytest.mark.parametrize("pot", [SquaredPotential(), L1Potential(), ZeroPotential()])
def test_potential_grad_matches_autograd(pot):
    # keep away from the L1 kink at 0
    z = _rand(6, 3) + 5.0
    zg = z.clone().requires_grad_(True)
    pot.energy(zg).sum().backward()
    assert torch.allclose(zg.grad, pot.grad(z), atol=1e-10)


# -- two-sided losses -------------------------------------------------------

def test_discrepancy_equals_potential_of_difference():
    zu, zv = _rand(4, 3), _rand(4, 3)
    loss = DiscrepancyLoss(SquaredPotential())
    # phi of the coboundary z_v - z_u (target - source)
    assert torch.allclose(loss.energy(zu, zv), SquaredPotential().energy(zv - zu))
    assert torch.allclose(loss.grad_u(zu, zv), -(zv - zu))
    assert torch.allclose(loss.grad_v(zu, zv), zv - zu)


def test_discrepancy_rejects_non_potential():
    with pytest.raises(TypeError):
        DiscrepancyLoss(CrossEntropyLoss())        # an EdgeLoss is not an EdgePotential


@pytest.mark.parametrize("loss", [DiscrepancyLoss(SquaredPotential()),
                                  CrossEntropyLoss("softmax"),
                                  CrossEntropyLoss("sigmoid"),
                                  ActivatedSquaredLoss("softmax"),
                                  ActivatedSquaredLoss("sigmoid")])
def test_edge_loss_grads_match_autograd(loss):
    zu = (_rand(5, 3)).clone().requires_grad_(True)
    zv = (_rand(5, 3)).clone().requires_grad_(True)
    loss.energy(zu, zv).sum().backward()
    with torch.no_grad():
        assert torch.allclose(zu.grad, loss.grad_u(zu, zv), atol=1e-10)
        assert torch.allclose(zv.grad, loss.grad_v(zu, zv), atol=1e-10)


# -- cross-entropy: logits on the source, a pinned label on the target ------

@pytest.mark.parametrize("act", ["softmax", "sigmoid"])
def test_cross_entropy_grad_u_is_the_discrepancy(act):
    # the activation's Jacobian cancels against the log: d l / d z_u = phi(z_u) - z_v
    torch.manual_seed(0)
    loss = CrossEntropyLoss(act)
    zu = _rand(6, 4)
    zv = torch.zeros(6, 4, dtype=torch.float64)
    zv[torch.arange(6), torch.randint(4, (6,))] = 1.0        # one-hot labels
    phi = torch.softmax(zu, dim=-1) if act == "softmax" else torch.sigmoid(zu)
    assert torch.allclose(loss.grad_u(zu, zv), phi - zv, atol=0)


def test_cross_entropy_sigmoid_grad_v_is_minus_the_logits():
    # log s(z) - log s(-z) = z, so the target-side gradient is exactly -z_u
    zu = _rand(5, 3)
    zv = (_rand(5, 3) > 0).double()
    assert torch.allclose(CrossEntropyLoss("sigmoid").grad_v(zu, zv), -zu, atol=1e-14)


def test_cross_entropy_softmax_matches_hand_formula():
    # -sum_i y_i log p_i on an exactly-known distribution
    zu = torch.tensor([[0.0, torch.log(torch.tensor(3.0)).item()]], dtype=torch.float64)
    p = torch.tensor([0.25, 0.75], dtype=torch.float64)       # softmax(0, log 3)
    zv = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(CrossEntropyLoss("softmax").energy(zu, zv),
                          -torch.log(p[:1]), atol=1e-14)


def test_cross_entropy_sigmoid_agrees_with_softmax_on_two_classes():
    # binary z is the two-class softmax with logits (z, 0); the costs must agree
    z = _rand(7, 1)
    y = (_rand(7, 1) > 0).double()
    binary = CrossEntropyLoss("sigmoid").energy(z, y)
    two_class = CrossEntropyLoss("softmax").energy(
        torch.cat([z, torch.zeros_like(z)], dim=-1),
        torch.cat([y, 1.0 - y], dim=-1))
    assert torch.allclose(binary, two_class, atol=1e-14)


@pytest.mark.parametrize("act", ["softmax", "sigmoid"])
def test_cross_entropy_decreases_toward_the_label(act):
    # descending grad_u moves the scores toward the label and lowers the cost
    loss = CrossEntropyLoss(act)
    zv = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    zu = torch.zeros(1, 3, dtype=torch.float64)
    prev = float("inf")
    for _ in range(20):
        e = float(loss.energy(zu, zv))
        assert e < prev
        prev = e
        zu = zu - 0.5 * loss.grad_u(zu, zv)


def test_cross_entropy_has_no_finite_agreement_point():
    # unlike every disagreement potential, its infimum is only approached as
    # ||z_u|| -> infinity -- which is why it needs a PINNED target
    loss = CrossEntropyLoss("softmax")
    zv = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    far = loss.energy(torch.tensor([[5.0, 0.0]], dtype=torch.float64), zv)
    farther = loss.energy(torch.tensor([[10.0, 0.0]], dtype=torch.float64), zv)
    assert float(far) > float(farther) > 0.0


def test_cross_entropy_softmax_grad_u_carries_the_label_sum():
    # the phi(z_u) - z_v form assumes a normalized label; the general gradient
    # scales phi by sum(z_v), and only that version matches autograd
    loss = CrossEntropyLoss("softmax")
    zu = _rand(4, 3)
    zv = _rand(4, 3)                                          # deliberately not normalized
    expected = torch.softmax(zu, -1) * zv.sum(-1, keepdim=True) - zv
    assert torch.allclose(loss.grad_u(zu, zv), expected, atol=0)
    assert not torch.allclose(loss.grad_u(zu, zv), torch.softmax(zu, -1) - zv)


def test_cross_entropy_shape_and_validation():
    loss = CrossEntropyLoss("softmax")
    assert loss.energy(_rand(2, 5, 3), _rand(2, 5, 3)).shape == (2, 5)
    assert as_edge_loss(loss) is loss
    with pytest.raises(ValueError):
        CrossEntropyLoss("tanh")
    with pytest.raises(TypeError):
        DiscrepancyLoss(CrossEntropyLoss())     # an EdgeLoss is not an EdgePotential


# -- ActivatedSquaredLoss ---------------------------------------------------

@pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
def test_activated_squared_vanishes_exactly_at_agreement(activation):
    """The property that distinguishes it from CrossEntropyLoss and lets it carry a
    relaxation: a FINITE, attainable zero at z_v = phi(z_u)."""
    loss = ActivatedSquaredLoss(activation)
    zu = _rand(4, 3)
    zv = (torch.softmax(zu, -1) if activation == "softmax" else torch.sigmoid(zu))
    assert torch.allclose(loss.energy(zu, zv), torch.zeros(4, dtype=zu.dtype), atol=1e-30)
    assert torch.allclose(loss.grad_u(zu, zv), torch.zeros_like(zu), atol=1e-30)
    assert torch.allclose(loss.grad_v(zu, zv), torch.zeros_like(zv), atol=1e-30)


@pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
def test_activated_squared_is_the_squared_cost_of_the_map_it_stands_in_for(activation):
    """It exists because phi cannot be a RestrictionMap. So it must equal the plain
    squared cost of the composite map F = phi o (affine) that the construction wants."""
    loss = ActivatedSquaredLoss(activation)
    zu, zv = _rand(4, 3), _rand(4, 3)
    phi = torch.softmax(zu, -1) if activation == "softmax" else torch.sigmoid(zu)
    assert torch.allclose(loss.energy(zu, zv), SQUARED.energy(phi - zv))


def test_activated_squared_sigmoid_grad_u_is_the_diagonal_jacobian():
    loss = ActivatedSquaredLoss("sigmoid")
    zu, zv = _rand(4, 3), _rand(4, 3)
    p = torch.sigmoid(zu)
    assert torch.allclose(loss.grad_u(zu, zv), p * (1 - p) * (p - zv), atol=0)


def test_activated_squared_softmax_grad_u_uses_the_full_jacobian():
    """J = diag(p) - p p^T, not just diag(p): the naive diagonal form is wrong."""
    loss = ActivatedSquaredLoss("softmax")
    zu, zv = _rand(4, 3), _rand(4, 3)
    p = torch.softmax(zu, -1)
    d = p - zv
    J = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)
    assert torch.allclose(loss.grad_u(zu, zv), torch.einsum("...ij,...i->...j", J, d))
    assert not torch.allclose(loss.grad_u(zu, zv), p * d)


def test_activated_squared_shape_and_validation():
    loss = ActivatedSquaredLoss("sigmoid")
    assert loss.energy(_rand(2, 5, 3), _rand(2, 5, 3)).shape == (2, 5)
    assert as_edge_loss(loss) is loss
    with pytest.raises(ValueError):
        ActivatedSquaredLoss("tanh")
    with pytest.raises(TypeError):
        DiscrepancyLoss(ActivatedSquaredLoss())  # an EdgeLoss is not an EdgePotential


# -- as_edge_loss bridge ----------------------------------------------------

def test_as_edge_loss_wraps_potential():
    wrapped = as_edge_loss(SquaredPotential())
    assert isinstance(wrapped, DiscrepancyLoss)


def test_as_edge_loss_passthrough():
    loss = CrossEntropyLoss()
    assert as_edge_loss(loss) is loss


def test_as_edge_loss_bad_type():
    with pytest.raises(TypeError):
        as_edge_loss(object())


def test_default_squared_instance():
    assert isinstance(SQUARED, SquaredPotential)


def test_potential_homogeneity_degrees():
    # phi(s z) == s^degree phi(z) for s > 0.
    assert SquaredPotential().degree == 2
    assert L1Potential().degree == 1
    z = _rand(4, 3)
    for pot in (SquaredPotential(), L1Potential()):
        assert torch.allclose(pot.energy(3.0 * z), 3.0 ** pot.degree * pot.energy(z))
