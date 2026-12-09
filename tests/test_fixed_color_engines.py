"""The fixed-stalk and grayscale/RGB engines run the same flows as their library sheaves."""

import json
import pathlib

import torch

from sheaf import infer
from support.hopfield import color as C
from support.hopfield import engine
from support.hopfield import fixed as FX
from support.hopfield.capacity import cues, library

D = torch.float64
CANDIDATES = pathlib.Path(__file__).resolve().parent.parent / "data/hopfield/fixed/candidates.json"


# --------------------------------------------------------------------- fixed stalks

def _fixed(P=64, nB=20):
    X = library(P, 59000)
    q, _ = cues(X, 59000)
    return X, q[:nB], FX.make(X, FX.SINGLE)


def _autograd(mem, x, y):
    xv, yv = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
    return torch.autograd.grad(mem.energy(xv, yv).sum(), (xv, yv))


def test_fixed_gradient_is_autograd_and_energy_is_the_library():
    X, q, mem = _fixed()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(20, FX.N, generator=g, dtype=D)
    y = 0.8 * torch.randn(20, FX.N, generator=g, dtype=D)
    gx, gy = mem.grads(x, y)
    ax, ay = _autograd(mem, x, y)
    assert torch.allclose(gx, ax, atol=1e-10) and torch.allclose(gy, ay, atol=1e-10)
    assert torch.allclose(mem.library_energy(x, y), mem.energy(x, y), atol=1e-10)


def test_fixed_gradient_with_the_box_wall_and_the_sketch():
    """The candidates with a box wall also carry the count-sketched term; neither is in the
    library build, so the gradient is checked against autograd alone."""
    cell = next(c for c in json.loads(CANDIDATES.read_text()) if c["box"] and c["kappa"])
    X = library(128, 59000)
    mem = FX.make(X, cell)
    g = torch.Generator().manual_seed(2)
    src = torch.randint(128, (20,), generator=g)
    x = torch.randn(20, FX.N, generator=g, dtype=D)
    y = 1.2 * X[src] + 0.4 * torch.randn(20, FX.N, generator=g, dtype=D)
    gx, gy = mem.grads(x, y)
    ax, ay = _autograd(mem, x, y)
    assert torch.allclose(gx, ax, atol=1e-10) and torch.allclose(gy, ay, atol=1e-10)
    assert (y.abs() > 1).any() and (mem.gsat(mem.code(y)[0]) > 0).any()   # both terms live


def test_fixed_flow_is_sheaf_infer():
    X, q, mem = _fixed()
    y0 = FX.hub_start(len(q), 59000)
    x1, y1, _ = FX.retrieve(mem, q, y0, steps=300)
    x2, y2 = mem.library_retrieve(q, y0, 300)
    assert torch.equal(engine.read(x1), engine.read(x2))
    assert float((x1 - x2).abs().max()) < 1e-10 and float((y1 - y2).abs().max()) < 1e-10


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
    sheaf, cost = C.build(cw)
    xs = C.library_state(cw, x0, torch.zeros(x0.shape[0], cw.P, dtype=D))
    n = cw.n
    xs = infer(sheaf, xs, free=[n], cost=cost, **ph1).x
    xs = infer(sheaf, xs, free=list(range(n + 1)), cost=cost, optimizer="gd", lr=lr2,
               steps=steps2).x
    return torch.stack(list(xs[:n]), dim=1).reshape(x0.shape[0], -1), xs[n]


def test_cw_energy_and_flow_are_the_library():
    lib = _synthetic(1)
    cw = C.memory(lib, CELL)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(8, lib.n, generator=g, dtype=D)
    z = 0.5 * torch.randn(8, lib.P, generator=g, dtype=D)
    sheaf, cost = C.build(cw)
    lib_e = sheaf.energy(C.library_state(cw, x, cw.s * z), cost=cost)
    assert torch.allclose(lib_e, cw.energy(x, z), atol=1e-12)
    ph = cw.protocol()
    ph1 = dict(ph["phase1"], steps=300)
    q = C.corrupt(lib, "gaussian", 0.4, per=2, seed=3).x
    xe, he = cw._run(q.clone(), torch.zeros(len(q), lib.P, dtype=D), move_x=False, **ph1)
    xe, he = cw._run(xe, he, move_x=True, optimizer="gd", lr=ph["phase2"]["lr"], steps=300)
    xl, hl = _library_run(cw, q, ph1, 300, ph["phase2"]["lr"])
    assert float((xe - xl).abs().max()) < 1e-10 and float((he - hl).abs().max()) < 1e-10


def test_rgb_energy_is_the_library_and_rcw_is_cw():
    lib = _synthetic(3)
    cw = C.memory(lib, CELL)
    g = torch.Generator().manual_seed(4)
    x = torch.randn(8, lib.n * 3, generator=g, dtype=D)
    z = 0.5 * torch.randn(8, lib.P, generator=g, dtype=D)
    sheaf, cost = C.build(cw)
    lib_e = sheaf.energy(C.library_state(cw, x, cw.s * z), cost=cost)
    assert torch.allclose(lib_e, cw.energy(x, z), atol=1e-12)
    # cue by cue against the reduced, batched engine. RCW runs its tail (a tenth of phase 2)
    # in 400-step blocks, so the two agree whenever phase 2 stops at a multiple of 4000 steps
    ph = cw.protocol()
    ph = dict(phase1=dict(ph["phase1"], steps=300), phase2=dict(ph["phase2"], steps=8000))
    q = C.corrupt(lib, "erase", 0.5, per=2, seed=5).x
    xr, zr, steps = C.RCW(cw).retrieve(q, [len(q)], **ph)
    xc, zc = cw.retrieve(q, **ph)
    assert steps == [cw.steps2]
    assert float((xr - xc).abs().max()) < 1e-9 and float((zr - zc).abs().max()) < 1e-9


def test_erasure_masks_depend_on_the_mask_dtype():
    """Single and double precision draw different erasure masks from one seed."""
    lib = _synthetic(1, rows=6, cols=6)
    a = C.corrupt(lib, "erase", 0.5, seed=7, mask_dtype=torch.float32).x
    b = C.corrupt(lib, "erase", 0.5, seed=7, mask_dtype=torch.float64).x
    assert not torch.equal(a, b)
    assert int((a == 0).sum()) == int((b == 0).sum())
