"""Appendix E.5, loop sheaf: the pick replayed from the selection records, and "within
0.009 of the nearest-pattern decoder at 4, 7 and 10 flipped pixels"."""

import argparse
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("hopfield_loop", ROOT / "scripts" / "hopfield_loop.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_the_pick_replays_from_the_selection_records():
    r = S.replay(S.DATA)
    assert r["cell"] == {"rho": 1.0, "lam": 0.05, "mult": 1.0}
    assert S.Lp.valid(r)


def test_within_0_009_of_the_nearest_pattern(tmp_path):
    _, gap = S.report(argparse.Namespace(records=S.DATA, out=tmp_path))
    assert gap <= 0.009
