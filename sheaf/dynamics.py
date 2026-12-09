"""The flows, as optimizers over the free variables, and the descent loop.

    "gd"         gradient descent: the explicit Euler step of heat flow
    "momentum"   torch's step b <- beta b + g, x <- x - lr b, which from b = 0 is the moving
                 average m <- beta m + (1 - beta) g, x <- x - eta m with eta = lr / (1 - beta)
    "rmsprop"    RMSProp
    "adam"       Adam, with bias correction
    "adam_nobc"  Adam without bias correction
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


class AdamNoBC(torch.optim.Optimizer):
    """Adam without bias correction, m and s starting at zero:

        m <- b1 m + (1 - b1) g,   s <- b2 s + (1 - b2) g^2,   x <- x - lr m / (sqrt(s) + eps).

    bias_correction=True gives torch.optim.Adam's update, operation for operation.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, bias_correction=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      bias_correction=bias_correction))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, eps = group["lr"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g.conj(), value=1 - b2)
                if group["bias_correction"]:
                    k = st["step"]
                    denom = (v.sqrt() / ((1 - b2 ** k) ** 0.5)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / (1 - b1 ** k))
                else:
                    p.addcdiv_(m, v.sqrt().add_(eps), value=-lr)
        return loss


# Each optimizer, with the hyperparameters it takes beside lr and their defaults.
_OPTIMIZERS = {
    "gd":        (torch.optim.SGD,     {}),
    "momentum":  (torch.optim.SGD,     {"momentum": 0.9}),
    "rmsprop":   (torch.optim.RMSprop, {"alpha": 0.99, "eps": 1e-8}),
    "adam":      (torch.optim.Adam,    {"betas": (0.9, 0.999), "eps": 1e-8}),
    "adam_nobc": (AdamNoBC,            {"betas": (0.9, 0.999), "eps": 1e-8,
                                        "bias_correction": False}),
}


def make_optimizer(variables, name, lr, **hparams):
    """The optimizer `name` over `variables`; hparams overrides the defaults above."""
    if name not in _OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {list(_OPTIMIZERS)}")
    cls, defaults = _OPTIMIZERS[name]
    if set(hparams) - set(defaults):
        raise ValueError(f"{name!r} takes {sorted(defaults)}, got {sorted(hparams)}")
    return cls(list(variables), lr=lr, **{**defaults, **hparams})


@dataclass
class OptimizeResult:
    """energies: [V(x_0), V(x_1), ...] (n_steps + 1 values); trajectory: the `record`
    snapshots, from the initial state on; steps: the steps run."""
    energies: torch.Tensor
    trajectory: list = field(default_factory=list)
    steps: int = 0


def descend(step_fn, energy_fn, *, steps, record=None, tol=None):
    """Call step_fn() up to `steps` times, evaluating energy_fn() before the first step
    and after each one; stop early once the energy changes by less than `tol`. `record`,
    if given, is called at the same moments. Returns (energies, trajectory, steps run)."""
    trajectory = [record()] if record is not None else []
    with torch.no_grad():
        e = float(energy_fn())
    energies = [e]
    prev = e
    n = 0
    for _ in range(steps):
        step_fn()
        n += 1
        with torch.no_grad():
            e = float(energy_fn())
        energies.append(e)
        if record is not None:
            trajectory.append(record())
        if tol is not None and abs(prev - e) < tol:
            break
        prev = e
    return torch.tensor(energies, dtype=torch.float64), trajectory, n


def minimize(variables, loss_fn, *, optimizer="adam", lr=1e-2, steps=100, record=None,
             tol=None, **hparams):
    """Minimize loss_fn() over the leaf tensors `variables`. Returns an OptimizeResult."""
    variables = list(variables)
    opt = make_optimizer(variables, optimizer, lr, **hparams)

    def step():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()

    energies, trajectory, n = descend(step, loss_fn, steps=steps, record=record, tol=tol)
    return OptimizeResult(energies=energies, trajectory=trajectory, steps=n)
