"""Optimizers for sheaf dynamics.

A thin, uniform interface over torch.optim for the gradient-based dynamics used
by both training (minimize the energy over restriction-map parameters) and
inference (minimize it over free vertex values):

    "gd"        gradient descent, the forward-Euler step of heat flow
    "momentum"  gradient descent with momentum (torch's heavy-ball form)
    "rmsprop"   RMSProp
    "adam"      Adam, with torch's bias correction
    "adam_nobc" Adam without bias correction
    "adamw"     Adam with decoupled weight decay

Each name is a different flow, not a different speed, and each has its own shape
hyperparameters (`momentum`; `alpha`/`eps`; `betas`/`eps`) alongside `lr` and
`weight_decay`. They are passed as keywords and validated against the chosen
optimizer.

torch's momentum step is b <- beta b + g, x <- x - lr b. Started from b = 0 it is
the moving-average form m <- beta m + (1 - beta) g, x <- x - eta m with
eta = lr / (1 - beta).

`minimize` runs the loop given leaf `variables` and a `loss_fn` closure returning
the scalar energy to minimize; it records the energy trace and, optionally, a
per-step trajectory snapshot (inference needs the full path). Everything here is
autograd-based; the explicit-gradient ("euler") inference path lives in infer.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


class AdamNoBC(torch.optim.Optimizer):
    """Adam without bias correction:

        m <- b1 m + (1 - b1) g,   s <- b2 s + (1 - b2) g^2,   x <- x - lr m / (sqrt(s) + eps)

    with m and s starting at zero. With `bias_correction=True` the step is
    torch.optim.Adam's single-tensor update, operation for operation, so the two
    modes differ by the correction alone.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 bias_correction=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay,
                                      bias_correction=bias_correction))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad if wd == 0 else p.grad.add(p, alpha=wd)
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
                    step_size = lr / (1 - b1 ** k)
                    denom = (v.sqrt() / ((1 - b2 ** k) ** 0.5)).add_(eps)
                    p.addcdiv_(m, denom, value=-step_size)
                else:
                    denom = v.sqrt().add_(eps)
                    p.addcdiv_(m, denom, value=-lr)
        return loss


# For each optimizer: its class and the shape hyperparameters it accepts, with the
# defaults used when the caller does not name one. `lr` and `weight_decay` are
# separate because every optimizer here takes them.
_OPTIMIZERS = {
    "gd":        (torch.optim.SGD,     {}),
    "momentum":  (torch.optim.SGD,     {"momentum": 0.9}),
    "rmsprop":   (torch.optim.RMSprop, {"alpha": 0.99, "eps": 1e-8}),
    "adam":      (torch.optim.Adam,    {"betas": (0.9, 0.999), "eps": 1e-8}),
    "adam_nobc": (AdamNoBC,            {"betas": (0.9, 0.999), "eps": 1e-8,
                                        "bias_correction": False}),
    "adamw":     (torch.optim.AdamW,   {"betas": (0.9, 0.999), "eps": 1e-8}),
}


def make_optimizer(variables, name="adam", lr=1e-2, *, weight_decay=0.0, **hparams):
    """Construct an optimizer by name over `variables`.

    name: one of the keys of _OPTIMIZERS (see the module docstring). `weight_decay`
    adds L2 regularization -- coupled (through the optimizer metric) for every name
    but "adamw", where it is decoupled.

    **hparams sets the shape of the chosen flow -- `momentum` for "momentum",
    `alpha`/`eps` for "rmsprop", `betas`/`eps` for the Adam variants -- and REJECTS
    a name the chosen optimizer does not use, rather than silently dropping it.
    """
    variables = list(variables)
    if name not in _OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {list(_OPTIMIZERS)}")
    cls, defaults = _OPTIMIZERS[name]
    stray = set(hparams) - set(defaults)
    if stray:
        raise ValueError(
            f"optimizer {name!r} takes no {sorted(stray)}; it accepts "
            f"{sorted(defaults) or 'no hyperparameters beyond lr and weight_decay'}")
    return cls(variables, lr=lr, weight_decay=weight_decay, **{**defaults, **hparams})


@dataclass
class OptimizeResult:
    """Outcome of `minimize`.

    energies: (n_steps + 1,) tensor, the loss before the first step and after each one.
    trajectory: per-step snapshots from `record` (initial state first), else empty.
    steps: number of steps actually run (< requested if `tol` triggered).
    """
    energies: torch.Tensor
    trajectory: list = field(default_factory=list)
    steps: int = 0


def descend(step_fn, energy_fn, *, steps, record=None, tol=None):
    """Generic descent loop shared by minimize, infer's euler path, and joint.

    Records the energy AFTER every step, plus the initial value, so

        energies = [E(x_0), E(x_1), ..., E(x_final)]

    is aligned index-for-index with the trajectory ([x_0, ..., x_final]) and
    energies[-1] is exactly the energy of the returned state.

    Args:
        step_fn: () -> None, performs one update of the state.
        energy_fn: () -> scalar tensor, the energy at the current state (evaluated
            under no_grad here).
        steps: maximum number of steps.
        record: optional () -> snapshot, appended for the initial state and after
            each step.
        tol: optional early-stop when |Delta energy| < tol between consecutive steps.

    Returns:
        (energies tensor, trajectory list, n_steps).
    """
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


def minimize(variables, loss_fn, *, optimizer="adam", lr=1e-2, steps=100,
             record=None, tol=None, **hparams):
    """Minimize `loss_fn()` over leaf `variables` with the chosen optimizer.

    Args:
        variables: iterable of leaf tensors with requires_grad=True.
        loss_fn: () -> scalar tensor, differentiable in `variables` (also used to
            evaluate the energy trace).
        optimizer, lr, **hparams: forwarded to make_optimizer.
        steps: maximum number of optimizer steps.
        record: optional () -> snapshot (see descend).
        tol: optional early-stop when |Delta energy| < tol between consecutive steps.

    Returns:
        OptimizeResult(energies, trajectory, steps); energies = [E(x_0), ..., E(x_final)].
    """
    variables = list(variables)
    opt = make_optimizer(variables, optimizer, lr, **hparams)

    def step():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()

    energies, trajectory, n = descend(step, loss_fn, steps=steps, record=record, tol=tol)
    return OptimizeResult(energies=energies, trajectory=trajectory, steps=n)
