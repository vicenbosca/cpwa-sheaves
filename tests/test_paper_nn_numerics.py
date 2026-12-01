"""Appendix D.2's numbers, rebuilt from the shipped records by scripts/nn_numerics.py and
compared with the values the paper prints."""

import importlib.util
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nn_numerics", ROOT / "scripts" / "nn_numerics.py")
nn_numerics = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nn_numerics)

from support.nn import relaxed as R          # noqa: E402

METHODS = ("gd", "momentum", "rmsprop", "adam")

# the median relaxation gap relative to the per-pattern energy, as printed (1H, 2H)
PRINTED_GAP = {"gd": ("14%", "0.2%"), "momentum": ("0.01%", "0.03%"),
               "rmsprop": ("37%", "52%"), "adam": ("16%", "7%")}


@pytest.fixture(scope="module")
def n():
    return nn_numerics.numbers(nn_numerics.DATA)


def test_bias_correction(n):
    """Uncorrected better on 10 of the 30 seeds with one hidden layer, 19 with two."""
    assert (n["bias"]["1H"]["uncorrected_better"], n["bias"]["1H"]["n"]) == (10, 30)
    assert (n["bias"]["2H"]["uncorrected_better"], n["bias"]["2H"]["n"]) == (19, 30)


def test_sequential_update_is_better_than_simultaneous(n):
    cells = n["update"].values()
    assert not any(c["p"] < 0.05 and c["sequential_better"] < c["n"] / 2 for c in cells)
    assert sum(c["resolved"] for c in cells) == 6


def test_relaxation_gap_medians(n):
    for m, printed in PRINTED_GAP.items():
        for arch, want in zip(("1H", "2H"), printed):
            assert nn_numerics._pct(n["gap"][f"{arch}|{m}"]["gap_fraction"]) == want, (arch, m)


def test_stalk_step_at_its_stability_limit(n):
    """eta_A lambda_max ~ 2 in every cell."""
    for cell in n["gap"].values():
        assert abs(cell["etaA_lam_at_end_max"] - 2) < 0.1


def test_W2_held_at_two_over_eta_minus_one(n):
    """About 12 for gradient descent and Momentum, 3 for RMSProp and Adam."""
    for m, want in (("gd", 12), ("momentum", 12), ("rmsprop", 3), ("adam", 3)):
        c = n["gap"][f"1H|{m}"]
        assert round(c["W2_sq"]) == want
        assert abs(c["W2_sq"] / c["W2_target"] - 1) < 0.02


def test_relaxed_1h_norms_grow(n):
    """Increases on all 30 seeds; 1.5e4 with Adam, around 50 for the others; test MSE of
    the same order."""
    r = n["relaxed1h"]
    assert all(c["W2_increased"] == c["n"] == 30 for c in r.values())
    assert f"{r['adam']['W2_sq_end']:.1e}" == "1.5e+04"
    assert all(40 < r[m]["W2_sq_end"] < 70 for m in ("gd", "momentum", "rmsprop"))
    assert all(0.5 < c["test_relaxed"] / c["test_lagged"] < 2 for c in r.values())


def test_relaxed_1h_growth_mechanisms(n):
    """Cancelled by the activations (gd, momentum); on units that do not affect the training
    predictions (RMSProp, Adam)."""
    r = n["relaxed1h"]
    assert r["gd"]["cos_parts"] < -0.9 and r["momentum"]["cos_parts"] < -0.9
    assert r["rmsprop"]["dead_share"] > 0.5 and r["adam"]["dead_share"] > 0.5


def test_relaxed_2h(n):
    """No optimizer improves; RMSProp worse on 28 of 30; both norms increase in the relaxed
    runs and change little in the original ones; the W3 growth is mostly on live units."""
    r = n["relaxed2h"]
    assert not any(c["relaxed_resolved_better"] for c in r.values())
    assert r["rmsprop"]["lagged_better"] == 28 and r["rmsprop"]["lagged_resolved_better"]
    for c in r.values():
        for metric in ("W2_sq", "W3_sq"):
            assert c[metric]["relaxed_increased"] == 30
            assert abs(c[metric]["lagged_median_increase"]) < 0.1 * c[metric]["lagged_end"]
        assert c["live_share_W3"] > 0.5


def test_relaxed_rate_selection_replays(n):
    assert n["relaxed1h_replay"] and n["relaxed2h_replay"]


# --------------------------------------------------------------- the solvers themselves

def _random_maps(dims, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(b, a, generator=g, dtype=torch.float64),
             torch.randn(b, generator=g, dtype=torch.float64))
            for a, b in zip(dims[:-1], dims[1:])]


def test_closed_form_is_the_1h_minimizer():
    Ws = _random_maps([2, 6, 1], 0)
    g = torch.Generator().manual_seed(1)
    X = torch.randn(15, 2, generator=g, dtype=torch.float64)
    Y = torch.randn(15, 1, generator=g, dtype=torch.float64)
    A_star = R.closed_form_1h(Ws, X, Y)
    _, grad = R.energy_grad(Ws, X, Y, A_star, [6])
    assert float(grad.abs().max()) < 1e-12


def test_exact_solve_ends_where_descent_cannot_improve():
    Ws = _random_maps([2, 10, 8, 1], 2)
    g = torch.Generator().manual_seed(3)
    X = torch.randn(12, 2, generator=g, dtype=torch.float64)
    Y = torch.randn(12, 1, generator=g, dtype=torch.float64)
    A, E, _, _, _ = R.exact_solve(Ws, X, Y, R.forward_state(Ws, X))
    E2 = R.descend(Ws, X, Y, A, list(R.HD))[1]
    assert float((E - E2).max()) <= 1e-12
