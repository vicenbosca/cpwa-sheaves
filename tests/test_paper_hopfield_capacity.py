"""Appendix E.4 (capacity) as printed, rebuilt from the shipped records."""

import importlib.util
import math
import pathlib

import pytest

from support.hopfield import capacity as C

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "hopfield" / "capacity"
_spec = importlib.util.spec_from_file_location("hopfield_capacity",
                                               ROOT / "scripts" / "hopfield_capacity.py")
HC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HC)


@pytest.fixture(scope="module")
def numbers():
    summ, base = HC.summaries(DATA)
    return HC.numbers(summ, base), summ, base


def test_selection_replays_to_the_recorded_picks():
    have = HC.records(DATA, "select")
    picks = HC.load_json(DATA, "picks.json")
    for P in C.PS:
        assert C.final(have, P) == picks[f"n25|capwall|{P}"], P
    # 5 of the 7 picks lie outside the stated grid 0.75 <= omega <= 6, 0.2 <= c <= 0.42
    outside = [P for P in C.PS
               if not (0.75 <= picks[f"n25|capwall|{P}"]["pick"]["omega"] <= 6
                       and 0.2 <= picks[f"n25|capwall|{P}"]["pick"]["c"] <= 0.42)]
    assert outside == [16, 64, 128, 512, 1024]


def test_recall_falls_to_half_near_460(numbers):
    n, summ, _ = numbers
    assert abs(n["p_half"] - 460) < 10
    assert all(r["n"] == 30 for r in (summ["cells"][f"n25|capwall|{P}"]["recall"] for P in C.PS))


def test_at_most_0_09_below_the_nearest_pattern_decoder(numbers):
    n, summ, _ = numbers
    assert n["max_gap_to_nearest"] <= 0.09
    assert all(summ["cells"][f"n25|capwall|{P}"]["recall"]["mean"]
               <= summ["cells"][f"n25|capwall|{P}"]["nn"]["mean"] for P in C.PS)


def test_code_vanishes_and_x_shrinks_from_128_on(numbers):
    n, _, _ = numbers
    for P in C.PS:
        if P >= 128:
            assert n["zmax_median"][P] < 0.05 and n["absx_mean"][P] < 0.25, P
        else:
            assert n["zmax_median"][P] > 0.6, P


def test_classical_rules(numbers):
    n, _, base = numbers
    assert round(n["projection"][16], 3) == 0.034
    assert all(n["projection"][P] == 0.0 for P in C.PS[1:])
    assert all(n["projection_rank"][P] == [25] for P in C.PS[1:])
    assert n["hebbian_max"] <= 0.005 and not base["hebbian_plotted"]


def test_bounded_sublevel_sets(numbers):
    n, _, _ = numbers
    assert n["hull_inside"][32] == 0            # 0 outside the hull: bounded, every library
    assert n["hull_inside"][64] == 29           # fails for almost all from P = 64 on
    assert all(n["hull_inside"][P] == 30 for P in (128, 256, 512, 1024))
    t = n["traj_max"]
    assert all(math.isfinite(v) for v in t.values()) and t["xmax"] < 2 and t["z1max"] < 4
