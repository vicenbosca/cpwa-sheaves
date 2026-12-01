"""Tests for sheaf.dynamics: optimizer factory and the minimize loop."""

import pytest
import torch

from sheaf.dynamics import make_optimizer, minimize, OptimizeResult


def test_make_optimizer_types():
    v = [torch.zeros(2, requires_grad=True)]
    assert isinstance(make_optimizer(v, "gd"), torch.optim.SGD)
    assert isinstance(make_optimizer(v, "momentum"), torch.optim.SGD)
    assert isinstance(make_optimizer(v, "rmsprop"), torch.optim.RMSprop)
    assert isinstance(make_optimizer(v, "adam"), torch.optim.Adam)


def test_make_optimizer_momentum_is_set():
    v = [torch.zeros(2, requires_grad=True)]
    opt = make_optimizer(v, "momentum", lr=0.1, momentum=0.5)
    assert opt.param_groups[0]["momentum"] == 0.5
    assert make_optimizer(v, "gd").param_groups[0]["momentum"] == 0


def test_make_optimizer_unknown_raises():
    with pytest.raises(ValueError):
        make_optimizer([torch.zeros(1, requires_grad=True)], "nesterov")


def test_make_optimizer_adamw():
    v = [torch.zeros(2, requires_grad=True)]
    assert isinstance(make_optimizer(v, "adamw"), torch.optim.AdamW)


def test_make_optimizer_weight_decay():
    v = [torch.zeros(2, requires_grad=True)]
    for name in ("gd", "momentum", "rmsprop", "adam", "adamw"):
        opt = make_optimizer(v, name, weight_decay=0.1)
        assert opt.param_groups[0]["weight_decay"] == 0.1


# -- shape hyperparameters --------------------------------------------------

@pytest.mark.parametrize("name,hparams", [
    ("momentum", {"momentum": 0.5}),
    ("rmsprop", {"alpha": 0.8, "eps": 1e-6}),
    ("adam", {"betas": (0.5, 0.9), "eps": 1e-6}),
    ("adamw", {"betas": (0.5, 0.9)}),
])
def test_hparams_reach_the_optimizer(name, hparams):
    v = [torch.zeros(2, requires_grad=True)]
    group = make_optimizer(v, name, lr=0.1, **hparams).param_groups[0]
    for key, want in hparams.items():
        assert group[key] == want


def test_hparams_default_when_not_named():
    v = [torch.zeros(2, requires_grad=True)]
    assert make_optimizer(v, "rmsprop").param_groups[0]["alpha"] == 0.99
    assert make_optimizer(v, "adam").param_groups[0]["betas"] == (0.9, 0.999)
    assert make_optimizer(v, "momentum").param_groups[0]["momentum"] == 0.9


@pytest.mark.parametrize("name,bad", [
    ("gd", {"momentum": 0.9}),          # gd IS the no-momentum flow
    ("momentum", {"betas": (0.5, 0.9)}),
    ("adam", {"momentum": 0.9}),
    ("rmsprop", {"betas": (0.5, 0.9)}),
])
def test_hparams_rejected_for_the_wrong_optimizer(name, bad):
    # silently dropping these would report a tuned run that never happened
    with pytest.raises(ValueError, match="takes no"):
        make_optimizer([torch.zeros(1, requires_grad=True)], name, **bad)



def test_minimize_forwards_hparams():
    # momentum=0 makes "momentum" exactly gd, so the two must agree step for step
    def run(**kw):
        v = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
        return minimize([v], lambda: (v ** 2).sum(), lr=0.1, steps=20, **kw).energies

    assert torch.allclose(run(optimizer="momentum", momentum=0.0), run(optimizer="gd"))
    assert not torch.allclose(run(optimizer="momentum", momentum=0.9), run(optimizer="gd"))


@pytest.mark.parametrize("opt,lr,steps", [
    ("gd", 0.2, 200),
    ("momentum", 0.1, 200),
    ("rmsprop", 0.05, 400),
    ("adam", 0.1, 400),
])
def test_minimize_converges_on_quadratic(opt, lr, steps):
    torch.manual_seed(0)
    target = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    res = minimize([v], lambda: ((v - target) ** 2).sum(),
                   optimizer=opt, lr=lr, steps=steps)
    assert isinstance(res, OptimizeResult)
    assert res.energies[-1] < 1e-6                     # reached the minimum
    assert torch.allclose(v.detach(), target, atol=1e-3)
    assert res.energies[0] > res.energies[-1]          # decreased


def test_energies_trace_semantics():
    # energies = [E(x_0), ..., E(x_final)]: one more than steps, aligned with trajectory,
    # energies[-1] is the settled energy (consistent across all paths).
    v = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    res = minimize([v], lambda: (v - 1.0).pow(2).sum(), optimizer="gd", lr=0.1, steps=10,
                   record=lambda: v.detach().clone())
    assert res.energies.shape == (11,)
    assert res.steps == 10
    assert res.energies.dtype == torch.float64
    assert len(res.trajectory) == 11
    for i, snap in enumerate(res.trajectory):
        assert res.energies[i].item() == pytest.approx((snap - 1.0).pow(2).sum().item(), abs=1e-9)


def test_record_trajectory():
    v = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    res = minimize([v], lambda: (v - 1.0).pow(2).sum(),
                   optimizer="gd", lr=0.1, steps=5,
                   record=lambda: v.detach().clone())
    assert len(res.trajectory) == 6                    # initial + one per step
    # snapshots are independent clones, not aliases of the live variable
    assert not torch.equal(res.trajectory[0], res.trajectory[-1])
    assert res.trajectory[0].data_ptr() != v.data_ptr()


def test_tol_early_stop():
    v = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    res = minimize([v], lambda: (v ** 2).sum(),
                   optimizer="gd", lr=0.1, steps=10_000, tol=1e-12)
    assert res.steps < 10_000                          # stopped early on convergence


def test_no_record_empty_trajectory():
    v = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    res = minimize([v], lambda: (v ** 2).sum(), optimizer="adam", steps=3)
    assert res.trajectory == []


# -- Adam without bias correction ---------------------------------------------

def _adam_run(opt_factory, steps=50):
    torch.manual_seed(0)
    p = torch.randn(7, dtype=torch.float64, requires_grad=True)
    target = torch.randn(7, dtype=torch.float64)
    opt = opt_factory([p])
    for _ in range(steps):
        opt.zero_grad()
        ((p - target) ** 4).sum().backward()
        opt.step()
    return p.detach()


def test_adam_nobc_with_correction_is_torch_adam_bit_for_bit():
    from sheaf.dynamics import AdamNoBC
    ours = _adam_run(lambda ps: AdamNoBC(ps, lr=0.01, betas=(0.9, 0.99), bias_correction=True))
    ref = _adam_run(lambda ps: torch.optim.Adam(ps, lr=0.01, betas=(0.9, 0.99)))
    assert torch.equal(ours, ref)


def test_adam_nobc_is_the_moving_average_update():
    """m <- b1 m + (1-b1) g, s <- b2 s + (1-b2) g^2, x <- x - lr m / (sqrt(s) + eps)."""
    lr, b1, b2, eps = 0.03, 0.9, 0.999, 1e-8
    p = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
    opt = make_optimizer([p], "adam_nobc", lr)
    x, m, s = p.detach().clone(), torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    for _ in range(20):
        opt.zero_grad()
        (p ** 2).sum().backward()
        opt.step()
        g = 2 * x
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        x = x - lr * m / (s.sqrt() + eps)
    assert torch.allclose(p.detach(), x, atol=1e-14)


def test_momentum_is_the_moving_average_form():
    """torch's b <- beta b + g at lr is m <- beta m + (1-beta) g at eta = lr / (1-beta)."""
    beta, eta = 0.9, 0.065
    p = torch.tensor([1.0, -0.5], dtype=torch.float64, requires_grad=True)
    opt = make_optimizer([p], "momentum", eta * (1 - beta), momentum=beta)
    x, m = p.detach().clone(), torch.zeros(2, dtype=torch.float64)
    for _ in range(30):
        opt.zero_grad()
        (p ** 2).sum().backward()
        opt.step()
        m = beta * m + (1 - beta) * 2 * x
        x = x - eta * m
    assert torch.allclose(p.detach(), x, atol=1e-14)
