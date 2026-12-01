"""The Appendix E.5 engines run the same flows as their library builds through sheaf.infer.

Short runs (300 + 300 steps) on a few cues: read-outs identical, states equal to rounding.
"""

import torch

from support.hopfield import engine, local, loop, patterns, protocol, window

X = patterns.digits()
STEPS = 300


def _engine_heat(mem, cues, steps=STEPS, lr=0.02):
    with torch.no_grad():
        x = cues.clone()
        h = torch.zeros(len(x), mem.d, dtype=torch.float64)
        x, h = engine.phase(mem, x, h, free_x=False, optimizer="gd", lr=lr, steps=steps)
        return engine.phase(mem, x, h, free_x=True, optimizer="gd", lr=lr, steps=steps)


def test_rewired_graphs_are_connected_with_the_grid_degrees():
    grid = local.grid_edges()
    deg = lambda e: sorted(torch.bincount(torch.tensor(e).reshape(-1), minlength=35).tolist())
    for d in protocol.DRAWS[:3]:
        e = local.rewire_edges(local.REWIRE_SEED + d)
        assert local.connected(e) and len(e) == len(grid) and deg(e) == deg(grid)


def test_hub_engine_is_the_library():
    cues = protocol.heldout(X, protocol.DRAWS[0], 7)[0][:12]
    for arm in ("grid", "rewire"):
        mem = local.memory(X, local.arm_edges(arm, protocol.DRAWS[0]))
        x, h = _engine_heat(mem, cues)
        xl, hl = local.library_retrieve(mem, cues, steps=STEPS)
        assert torch.equal(engine.read(x), engine.read(xl))
        assert (x - xl).abs().max() < 1e-10 and (h - hl).abs().max() < 1e-10


def test_window_engine_is_the_library():
    """Read-outs identical. States can differ: where a shared pixel's two data edges cancel a
    code's pull exactly, the engine holds the code at 0 (sign(0) = 0 in the capped anchor),
    while the library's per-edge sum leaves ~1e-17 that the anchor's L1 potential kicks by
    omega / s. The second half pins that mechanism on the worst cue."""
    from sheaf import infer
    lib = window.library(62000)
    cues = torch.as_tensor(window.cue_set(lib, 62000, (4,), 7)[0][:12], dtype=torch.float64)
    omega = 0.75
    mem = window.window_memory(lib, omega)
    x, h = _engine_heat(mem, cues)
    xl, hl = window.library_retrieve(mem, cues, steps=STEPS)
    assert torch.equal(engine.read(x), engine.read(xl))
    i = int((h - hl).abs().max(1).values.argmax())
    if float((h - hl).abs().max()) < 1e-10:
        return
    sheaf, cost = window.build(mem)
    c, K, n = cues[i:i + 1], mem.K, window.N
    xs = ([c[:, v:v + 1].clone() for v in range(n)]
          + [torch.zeros(1, K, dtype=torch.float64) for _ in range(sheaf.graph.n_vertices - n)])
    he, xe = torch.zeros(1, mem.d, dtype=torch.float64), c.clone()
    for _ in range(STEPS):
        prev = he.clone()
        xs = infer(sheaf, xs, free=list(range(n, n + mem.Wn)), cost=cost, optimizer="gd",
                   lr=0.02, steps=1).x
        with torch.no_grad():
            xe, he = engine.phase(mem, xe, he, free_x=False, optimizer="gd", lr=0.02, steps=1)
        hL = torch.cat(xs[n:n + mem.Wn], -1)
        gap = (hL - he).abs()
        if float(gap.max()) > 1e-12:
            j = int(gap.argmax())
            assert float(prev[0, j]) == 0.0                          # the code was exactly 0
            kick = float(gap[0, j]) / 0.02                            # the gradients' difference
            assert abs(kick - omega / window.S) < 1e-9               # = the capped weight
            return
    raise AssertionError("the states differ only in phase 2; expected a phase-1 kick")


def test_window_energy_is_the_library_energy():
    lib = window.library(62000)
    mem = window.window_memory(lib, 0.75)
    sheaf, cost = window.build(mem)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, window.N, generator=g, dtype=torch.float64)
    h = torch.randn(5, mem.d, generator=g, dtype=torch.float64)
    K = mem.K
    xs = ([x[:, v:v + 1] for v in range(window.N)] + [h[:, w * K:(w + 1) * K] for w in range(mem.Wn)]
          + [torch.zeros(5, K, dtype=torch.float64)] * (sheaf.graph.n_vertices - window.N - mem.Wn))
    assert torch.allclose(sheaf.energy(xs, cost=cost), mem.energy(x, h), atol=1e-10)


def test_loop_engine_is_the_library():
    cues = protocol.heldout(X, protocol.DRAWS[0], 7)[0][:12]
    lp = loop.Loop(X, rho=1.0, lam=0.05)
    lr = 1.0 / lp.curvature_bound()
    x, bits, _, _ = loop.heat(lp, cues, lr, STEPS, STEPS)
    xl, yl, zl = loop.library_heat(lp, cues, lr, STEPS, STEPS)
    assert torch.equal(bits, engine.read(xl))
    assert (x - xl).abs().max() < 1e-10


def test_loop_stores_the_digits_as_global_sections():
    """g(xi^k) = b_k, so (xi^k, s b_k, xi^k) has zero energy."""
    lp = loop.Loop(X, rho=1.0, lam=0.05)
    assert torch.allclose(lp.g(X), torch.eye(10, dtype=torch.float64), atol=1e-12)
    E = lp.energy(X, lp.s * torch.eye(10, dtype=torch.float64), X.clone())
    assert E.abs().max() < 1e-20
