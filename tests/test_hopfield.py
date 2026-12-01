"""Tests for sheaf.hopfield: the central-unit sheaf against its closed-form energy."""

import torch

from sheaf import hopfield as H

D = torch.float64


def _library(P=4, N=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(P, N, generator=g) < 0.5, -1.0, 1.0).to(D)


def closed_form(Xi, x, z, lam=H.LAM, omega=H.OMEGA, cap=H.CAP, zeta=H.ZETA):
    """The paper's V(x, z), written out."""
    fit = 0.5 * ((x - z @ Xi) ** 2).sum(-1)
    wells = 0.5 * lam ** 2 * ((x.abs() - 1) ** 2).sum(-1)
    capped = omega * torch.minimum(z.abs(), torch.tensor(cap, dtype=D)).sum(-1)
    wall = 0.5 * zeta * (torch.relu(-z) ** 2).sum(-1)
    return fit + wells + capped + wall


def test_energy_is_the_closed_form():
    Xi = _library()
    mem = H.central_unit(Xi)
    g = torch.Generator().manual_seed(1)
    x = 2 * torch.randn(11, 9, generator=g, dtype=D)
    z = torch.randn(11, 4, generator=g, dtype=D)
    assert torch.allclose(H.energy(mem, x, z), closed_form(Xi, x, z), atol=1e-12)


def test_stored_pairs_are_strict_local_minima_at_omega_c():
    """V(xi^k, b_k) = omega c, and every small perturbation raises it."""
    Xi = _library()
    mem = H.central_unit(Xi)
    codes = torch.eye(4, dtype=D)
    V0 = H.energy(mem, Xi, codes)
    assert torch.allclose(V0, torch.full((4,), H.OMEGA * H.CAP, dtype=D), atol=1e-12)
    g = torch.Generator().manual_seed(2)
    for k in range(4):
        q = 1e-3 * torch.randn(200, 9, generator=g, dtype=D)
        r = 1e-3 * torch.randn(200, 4, generator=g, dtype=D)
        V = H.energy(mem, Xi[k] + q, codes[k] + r)
        assert (V > V0[k]).all()


def test_negated_pairs_are_not_critical():
    """At (-xi^k, -b_k) the visible edges agree, V = omega c + zeta / 2, and the wall
    leaves a z_k gradient of -zeta."""
    Xi = _library()
    mem = H.central_unit(Xi)
    for k in range(4):
        x, z = -Xi[k:k + 1], -torch.eye(4, dtype=D)[k:k + 1]
        V = H.energy(mem, x, z.clone())
        assert torch.allclose(V, torch.tensor([H.OMEGA * H.CAP + H.ZETA / 2], dtype=D))
        zz = z.clone().requires_grad_(True)
        H.energy(mem, x, zz).sum().backward()
        assert abs(float(zz.grad[0, k]) + H.ZETA) < 1e-12


def test_retrieval_returns_a_stored_pattern_from_itself_and_records_its_path():
    Xi = _library()
    mem = H.central_unit(Xi)
    short = dict(optimizer="gd", lr=0.02, steps=300)
    r = H.retrieve(mem, Xi, phase1=short, phase2=short, record=True)
    assert torch.equal(r.bits, Xi)
    assert r.xs.shape == (601, 4, 9) and r.zs.shape == (601, 4, 4)
    assert torch.equal(r.xs[300], Xi)                 # pixels pinned through phase 1
    assert torch.equal(r.xs[-1], r.x) and torch.equal(r.zs[-1], r.z)
