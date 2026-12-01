"""The trap and two-pattern sheaves against the facts the paper states about them."""

import numpy as np

from support import toy


def test_trap_middle_cell_energy():
    """On [-1/2, 1/2] x [-1/12, 1/12], V = 2 x_u^2 + 2 x_v^2 + 0.045."""
    sh = toy.trap_sheaf()
    g = np.random.default_rng(0)
    p = np.stack([g.uniform(-0.5, 0.5, 50), g.uniform(-1 / 12, 1 / 12, 50)], 1)
    assert np.allclose(toy.energy(sh, p), 2 * p[:, 0] ** 2 + 2 * p[:, 1] ** 2 + 0.045,
                       atol=1e-14)


def test_trap_global_section_trap_and_saddle():
    """(0, 1) is a global section, (0, 0) a trap at 0.045, (0, 1/12) the saddle between
    them at 0.045 + 1/72."""
    sh = toy.trap_sheaf()
    V = toy.energy(sh, [(0, 1), (0, 0), (0, 1 / 12)])
    assert abs(V[0]) < 1e-15
    assert abs(V[1] - 0.045) < 1e-15
    assert abs(V[2] - (0.045 + 1 / 72)) < 1e-14


def test_trap_flows_end_where_the_paper_says():
    """tab:trap-optimizers: heat flow and RMSProp reach (0, 1) from the two starts
    (+-1, 1) only; Momentum and Adam from all seven."""
    sh = toy.trap_sheaf()
    settings = {"gd": dict(optimizer="gd", lr=0.03),
                "momentum": dict(optimizer="momentum", lr=0.0065, momentum=0.9),
                "rmsprop": dict(optimizer="rmsprop", lr=0.012, alpha=0.999, eps=1e-8),
                "adam": dict(optimizer="adam_nobc", lr=0.03, betas=(0.9, 0.999), eps=1e-8)}
    want = {"gd": "GGTTTTT", "momentum": "GGGGGGG", "rmsprop": "GGTTTTT", "adam": "GGGGGGG"}
    for name, kw in settings.items():
        runs = toy.flow(sh, toy.TRAP_STARTS, 20000, **kw)
        got = "".join("G" if toy.reaches_section(runs[:, b]) else "T"
                      for b in range(runs.shape[1]))
        assert got == want[name], name


def test_two_pattern_sections_and_flows():
    sh = toy.two_pattern_sheaf()
    V = toy.energy(sh, [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 0)])
    assert np.allclose(V[:2], 0, atol=1e-15) and (V[2:] > 0.1).all()
    runs = toy.flow(sh, toy.TWO_STARTS, 14000, optimizer="gd", lr=0.08)
    assert np.allclose(runs[-1], np.array(toy.TWO_PATTERNS), atol=1e-3)
