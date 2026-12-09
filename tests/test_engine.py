"""The batched engines run the same flows as the library's central-unit sheaf."""

import torch

from sheaf import hopfield as SH
from support.hopfield import engine, flows, patterns, protocol

X = patterns.digits()


def test_engine_energy_is_the_library_energy():
    mem, lib = engine.central(X), SH.central_unit(X)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(20, 35, generator=g, dtype=torch.float64)
    z = torch.randn(20, 10, generator=g, dtype=torch.float64)
    assert torch.allclose(engine.energy(mem, x, mem.s * z), SH.energy(lib, x, z), atol=1e-12)


def test_engine_retrieval_is_the_library_retrieval():
    mem, lib = engine.central(X), SH.central_unit(X)
    cues, src = protocol.heldout(X, protocol.DRAWS[0], 7)
    cues, src = cues[:40], src[:40]
    a = engine.retrieve(mem, cues)
    b = SH.retrieve(lib, cues)
    assert torch.equal(a.bits, b.bits)
    assert torch.allclose(a.x, b.x, atol=1e-12)
    assert torch.allclose(a.h / mem.s, b.z, atol=1e-12)


def test_flows_engine_is_the_library():
    """Appendix E.3's batched engine against the library, 300 + 300 steps on 40 cues: Adam in
    phase 1, then heat flow, Momentum and Adam in phase 2. (RMSProp always runs through the
    library.)"""
    cues = protocol.heldout(X, protocol.DRAWS[0], 7)[0][:40]
    bs = [("gd", 0.02), ("momentum", 0.00125), ("adam", 0.01)]
    a = flows.run(engine.central(X), cues, "adam", 0.01, bs, 300, 300)
    b = flows.library_run(SH.central_unit(X), cues, "adam", 0.01, bs, 300, 300)
    for (bits, finite), (bits_l, finite_l) in zip(a, b):
        assert finite and finite_l and torch.equal(bits, bits_l)
        assert (bits != torch.sign(cues)).any()             # the read-outs have moved


def test_the_watched_cue_is_seven_flips_of_five():
    cue, k = protocol.watched(X)
    assert k == 5 and int((cue[0] != X[5]).sum()) == 7


def test_references_split_ties():
    """One cue equidistant from two patterns scores 1/2 for the nearest-pattern decoder."""
    Xs = torch.tensor([[1., 1., 1., 1.], [1., 1., -1., -1.]], dtype=torch.float64)
    cue = torch.tensor([[1., 1., 1., -1.]], dtype=torch.float64)
    ref = patterns.references(Xs, cue, torch.tensor([0]), 1)
    assert float(ref["nn"]) == 0.5 and float(ref["nn_strict"]) == 0.0
    assert float(ref["map"]) == 0.5


def test_projection_stores_the_digits_and_hebbian_none():
    assert patterns.stored_as_fixed_points(patterns.projection(X), X) == 10
    assert patterns.stored_as_fixed_points(patterns.hebbian(X), X) == 0
