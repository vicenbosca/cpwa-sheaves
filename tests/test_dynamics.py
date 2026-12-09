"""sheaf.dynamics: the optimizers against the paper's recursions, and the descent loop."""

import pytest
import torch

from sheaf import make_optimizer, minimize
from sheaf.dynamics import AdamNoBC

D = torch.float64


def _run(opt_factory, steps=50):
    torch.manual_seed(0)
    p = torch.randn(7, dtype=D, requires_grad=True)
    target = torch.randn(7, dtype=D)
    opt = opt_factory([p])
    for _ in range(steps):
        opt.zero_grad()
        ((p - target) ** 4).sum().backward()
        opt.step()
    return p.detach()


def test_adam_nobc_with_bias_correction_is_torch_adam():
    ours = _run(lambda ps: AdamNoBC(ps, lr=0.01, betas=(0.9, 0.99), bias_correction=True))
    assert torch.equal(ours, _run(lambda ps: torch.optim.Adam(ps, lr=0.01, betas=(0.9, 0.99))))


def test_adam_nobc_is_the_moving_average_update():
    lr, b1, b2, eps = 0.03, 0.9, 0.999, 1e-8
    p = torch.tensor([1.0, -2.0], dtype=D, requires_grad=True)
    opt = make_optimizer([p], "adam_nobc", lr)
    x, m, s = p.detach().clone(), torch.zeros(2, dtype=D), torch.zeros(2, dtype=D)
    for _ in range(20):
        opt.zero_grad()
        (p ** 2).sum().backward()
        opt.step()
        g = 2 * x
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        x = x - lr * m / (s.sqrt() + eps)
    assert torch.allclose(p.detach(), x, atol=1e-14)


def test_momentum_is_the_moving_average_at_eta_lr_over_one_minus_beta():
    beta, eta = 0.9, 0.065
    p = torch.tensor([1.0, -0.5], dtype=D, requires_grad=True)
    opt = make_optimizer([p], "momentum", eta * (1 - beta), momentum=beta)
    x, m = p.detach().clone(), torch.zeros(2, dtype=D)
    for _ in range(30):
        opt.zero_grad()
        (p ** 2).sum().backward()
        opt.step()
        m = beta * m + (1 - beta) * 2 * x
        x = x - eta * m
    assert torch.allclose(p.detach(), x, atol=1e-14)


def test_hyperparameters_reach_the_optimizer_and_are_checked():
    p = [torch.zeros(1, dtype=D, requires_grad=True)]
    assert make_optimizer(p, "rmsprop", 0.1, alpha=0.9).param_groups[0]["alpha"] == 0.9
    assert make_optimizer(p, "momentum", 0.1).param_groups[0]["momentum"] == 0.9
    with pytest.raises(ValueError):
        make_optimizer(p, "gd", 0.1, momentum=0.9)
    with pytest.raises(ValueError):
        make_optimizer(p, "adamw", 0.1)


def test_minimize_records_every_step_and_stops_at_tol():
    x = torch.tensor([3.0], dtype=D, requires_grad=True)
    res = minimize([x], lambda: (x ** 2).sum(), optimizer="gd", lr=0.25, steps=5,
                   record=lambda: x.detach().clone())
    assert res.steps == 5 and len(res.energies) == len(res.trajectory) == 6
    assert torch.equal(torch.cat(res.trajectory), 3.0 * 0.5 ** torch.arange(6, dtype=D))
    assert float(res.energies[-1]) == float(x.detach() ** 2)
    x = torch.tensor([3.0], dtype=D, requires_grad=True)
    res = minimize([x], lambda: (x ** 2).sum(), optimizer="gd", lr=0.25, steps=1000, tol=1e-6)
    assert res.steps < 1000
