"""Appendix E.3 and tab:hopfield-dynamics as printed in the paper, rebuilt from the shipped
records."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import hopfield_dynamics as D                                  # noqa: E402
from support.hopfield import flows as F                        # noqa: E402

OPTS = ("gd", "momentum", "rmsprop", "adam")

# tab:hopfield-steps: eta_x, eta_z (3 significant digits), beta or beta1, beta2, eps
STEPS = {"gd": (0.02, 5.56e-4, None, None, None),
         "momentum": (0.0125, 3.47e-4, 0.9, None, None),
         "rmsprop": (0.001, 1.67e-4, None, 0.99, 1e-8),
         "adam": (0.001, 1.67e-4, 0.9, 0.999, 1e-8)}

# tab:hopfield-dynamics: 1-3 pooled, 4, 7, 10, mean over 1-10
DYNAMICS = {"gd": (0.995, 0.976, 0.879, 0.690, 0.899),
            "momentum": (0.996, 0.976, 0.879, 0.691, 0.900),
            "rmsprop": (0.992, 0.967, 0.862, 0.648, 0.884),
            "adam": (0.975, 0.899, 0.745, 0.442, 0.791)}

# tab:hopfield-phase-grid: rows phase 1, columns phase 2 (HF, Mom, RMS, Adam) at 7 then 10
GRID = {"gd": (0.879, 0.879, 0.869, 0.832, 0.690, 0.691, 0.644, 0.481),
        "momentum": (0.879, 0.879, 0.868, 0.831, 0.689, 0.691, 0.642, 0.479),
        "rmsprop": (0.877, 0.877, 0.862, 0.771, 0.693, 0.695, 0.648, 0.449),
        "adam": (0.880, 0.880, 0.847, 0.745, 0.691, 0.691, 0.621, 0.442)}


@pytest.fixture(scope="module")
def R():
    return D.results(D.DATA)


def test_step_selection_replays_to_the_printed_steps():
    have = D.records(D.DATA, "steps")
    used, pk = D.replay_steps(have)
    assert used == set(have)                       # every recorded rung, and only those
    for s in OPTS:
        lr, edge, _ = pk[s]
        assert not edge
        f = F.paper_form(s, lr)
        eta_x, eta_z, beta, beta2, eps = STEPS[s]
        assert float(f"{f['eta_x']:.3g}") == eta_x and float(f"{f['eta_z']:.3g}") == eta_z
        assert f.get("beta") == beta and f.get("beta2") == beta2 and f.get("eps_x") == eps
        if eps is not None:
            assert f["eps_z"] == pytest.approx(6 * eps)  # "6 epsilon on the hidden code"


def test_tab_hopfield_dynamics(R):
    for s, row in DYNAMICS.items():
        got = tuple(round(R["mean"][(s, s)][c], 3) for c, _ in D.COLUMNS)
        assert got == row, s
    assert R["finite"]


def test_tab_hopfield_phase_grid(R):
    for a, row in GRID.items():
        got = tuple(round(R["mean"][(a, b)][c], 3) for c in ("7", "10") for b in OPTS)
        assert got == row, a


def test_heat_flow_and_momentum(R):
    """Same up to 0.001; not resolved in any column; both better than RMSProp and Adam
    (resolved) in every column."""
    T = R["tests"]
    for c, _ in D.COLUMNS:
        assert abs(R["mean"][("gd", "gd")][c] - R["mean"][("momentum", "momentum")][c]) <= 0.001 + 1e-12
        assert not T[("diag", c, "gd", "momentum")]["resolved"]
        for a in ("gd", "momentum"):
            for b in ("rmsprop", "adam"):
                t = T[("diag", c, a, b)]
                assert t["resolved"] and t["diff"] > 0, (c, a, b)


def test_phase_grid_statements(R):
    T = R["tests"]
    for c in ("7", "10"):
        # RMSProp or Adam in phase 1, heat flow in phase 2: within 0.003, not resolved
        for a in ("rmsprop", "adam"):
            t = T[("vs_heat", c, a, "gd")]
            assert abs(t["diff"]) <= 0.003 + 1e-12 and not t["resolved"], (c, a)
        # RMSProp or Adam in phase 2: worse than heat flow, resolved, whatever phase 1 is
        for a in OPTS:
            for b in ("rmsprop", "adam"):
                t = T[("vs_heat", c, a, b)]
                assert t["resolved"] and t["diff"] < 0, (c, a, b)
        # Adam in phase 2: a first phase of Adam is worse than one of heat flow, resolved
        t = T[("phase1", c, "adam", "adam")]
        assert t["resolved"] and t["diff"] < 0
