"""The fixed-stalk and grayscale/RGB engines run the same flows as their library sheaves."""

import torch

from sheaf import infer
from support.hopfield import color as C
from support.hopfield import fixed as FX

D = torch.float64


# --------------------------------------------------------------------- fixed stalks

def _fixed(P=64, nB=20):
    X = FX.library(P, 59000)
    q, _ = FX.cues(X, FX.K, 59000)
    return X, q[:nB], FX.make(X, FX.SINGLE)


def test_fixed_gradient_is_autograd_and_energy_is_the_library():
    X, q, mem = _fixed()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(20, FX.N, generator=g, dtype=D)
    h = 0.8 * torch.randn(20, FX.N, generator=g, dtype=D) * mem.s
    gx, gh = mem.grads(x, h)
    xv, hv = x.clone().requires_grad_(True), h.clone().requires_grad_(True)
    ax, ah = torch.autograd.grad(mem.energy(xv, hv).sum(), (xv, hv))
    assert torch.allclose(gx, ax, atol=1e-10) and torch.allclose(gh, ah, atol=1e-10)
    assert torch.allclose(mem.library_energy(x, h), mem.energy(x, h), atol=1e-10)


def test_fixed_heat_flow_is_sheaf_infer():
    X, q, mem = _fixed()
    h0 = FX.hub_start(len(q), mem.d, mem.s, 59000)
    x1, h1, _ = FX.heat(mem, q, h0, lr=FX.LR, steps1=300, steps2=300)
    x2, h2 = mem.library_retrieve(q, h0, 300, 300, FX.LR)
    assert torch.equal(FX.engine.read(x1), FX.engine.read(x2))
    assert float((x1 - x2).abs().max()) < 1e-10 and float((h1 - h2).abs().max()) < 1e-10


def test_fixed_storage_is_exact():
    X, _, mem = _fixed(P=128)
    assert mem.residual() < 1e-12 and mem.hidden_units() == 2 * 128
    _, _, c = mem.code(X)
    assert torch.allclose(c, torch.eye(128, dtype=D), atol=1e-12)


# --------------------------------------------------------------------- gray / RGB

def _synthetic(d, P=6, rows=4, cols=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = 2 * torch.rand(P, rows * cols, d, generator=g, dtype=D) - 1
    return C.Library("synthetic", X, rows, cols)


CELL = (0.05, 0.35, 10.0, False)


def _library_run(cw, x0, ph1, steps2, lr2):
    sheaf, cost, stalks = C.build(cw)
    xs = C.library_state(cw, x0, torch.zeros(x0.shape[0], cw.P, dtype=D), stalks)
    n = len(xs) - 4
    xs = infer(sheaf, xs, free=[n], cost=cost, **ph1).x
    xs = infer(sheaf, xs, free=list(range(n + 1)), cost=cost, optimizer="gd", lr=lr2,
               steps=steps2).x
    return torch.stack(list(xs[:n]), dim=1).reshape(x0.shape[0], -1), xs[n]


def test_cw_energy_and_flow_are_the_library():
    lib = _synthetic(1)
    cw = C.cw_memory(lib, CELL)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(8, lib.n, generator=g, dtype=D)
    z = 0.5 * torch.randn(8, lib.P, generator=g, dtype=D)
    sheaf, cost, stalks = C.build(cw)
    lib_e = sheaf.energy(C.library_state(cw, x, cw.s * z, stalks), cost=cost)
    assert torch.allclose(lib_e, cw.energy(x, z), atol=1e-12)
    ph = cw.protocol()
    ph1 = dict(ph["phase1"], steps=300)
    q = C.corrupt(lib, "gaussian", 0.4, per=2, seed=3).x
    xe, he = cw._run(q.clone(), torch.zeros(len(q), lib.P, dtype=D), move_x=False, **ph1)
    xe, he = cw._run(xe, he, move_x=True, optimizer="gd", lr=ph["phase2"]["lr"], steps=300)
    xl, hl = _library_run(cw, q, ph1, 300, ph["phase2"]["lr"])
    assert float((xe - xl).abs().max()) < 1e-10 and float((he - hl).abs().max()) < 1e-10


def test_cwq_energy_is_the_library_and_rcw_is_the_full_flow():
    lib = _synthetic(3)
    cwq = C.cwq_memory(lib, CELL)
    g = torch.Generator().manual_seed(4)
    x = torch.randn(8, lib.n * 3, generator=g, dtype=D)
    z = 0.5 * torch.randn(8, lib.P, generator=g, dtype=D)
    sheaf, cost, stalks = C.build(cwq)
    lib_e = sheaf.energy(C.library_state(cwq, x, cwq.s * z, stalks), cost=cost)
    assert torch.allclose(lib_e, cwq.energy(x, z), atol=1e-12)
    # the same memory cue by cue (CW with CWQ's constants) against the reduced, batched engine
    cw = C.CW(lib.X, omega=cwq.omega, cap=cwq.cap, zeta=cwq.zeta, mu=cwq.mu)
    assert abs(cw.s - cwq.s) < 1e-12
    ph = cwq.protocol()
    # 4000-step stretches as in the protocol: RCW runs its tail (a tenth of phase 2) in
    # 400-step blocks, so the two agree whenever phase 2 stops at a multiple of 4000 steps
    ph = dict(phase1=dict(ph["phase1"], steps=300), phase2=dict(ph["phase2"], steps=8000))
    q = C.corrupt(lib, "erase", 0.5, per=2, seed=5).x
    xr, zr, steps = C.RCW(cwq).retrieve(q, [len(q)], **ph)
    xc, zc = cw.retrieve(q, **ph)
    assert steps == [cw.steps2]
    assert float((xr - xc).abs().max()) < 1e-9 and float((zr - zc).abs().max()) < 1e-9


def test_erasure_masks_depend_on_the_mask_dtype():
    """The erased pixels are drawn by torch.rand; single and double precision give different
    masks from one seed, which is why `corrupt` names the dtype it draws in."""
    lib = _synthetic(1, rows=6, cols=6)
    a = C.corrupt(lib, "erase", 0.5, seed=7, mask_dtype=torch.float32).x
    b = C.corrupt(lib, "erase", 0.5, seed=7, mask_dtype=torch.float64).x
    assert not torch.equal(a, b)
    assert int((a == 0).sum()) == int((b == 0).sum())
