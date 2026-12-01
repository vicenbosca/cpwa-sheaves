"""Appendix E.5, window sheaf, on the tilings (30 libraries, 1-10 flips)."""

import argparse
import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("hopfield_windows", ROOT / "scripts" / "hopfield_windows.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_picks_replay_from_the_rank_records():
    assert S.picks(S.records(S.DATA, "rank")) == {"window": 0.75, "central": 1.5}


def test_the_printed_numbers(tmp_path):
    p, d = S.report(argparse.Namespace(records=S.DATA, out=tmp_path))
    mean = lambda key, k: float(np.mean(d[key][k]))  # noqa: E731
    never = [mean("window|heldout", k) for k in S.LEVELS]
    assert round(min(never), 2) == 0.78 and round(max(never), 2) == 1.00      # "0.78 to 1.00"
    assert max(mean("central|heldout", k) for k in S.LEVELS) <= 0.002           # "at most 0.002"
    assert round(mean("central|seen", 10), 3) == 0.965                          # "0.965 ..."
    assert round(mean("window|seen", 10), 3) == 0.804                           # "... and 0.804"
    from support import harness as H
    for k in (4, 6, 8, 10):                                                     # "resolved at 4, 6, 8, 10"
        p_, _, _ = H.sign_test([a - b for a, b in zip(d["window|seen"][k], d["central|seen"][k])])
        assert p_ < 0.05
