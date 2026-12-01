"""Appendix E.5, distributed hub: "within 0.006 of the central-unit sheaf at 4, 7 and 10
flipped pixels", for springs along the grid and along the rewired graph."""

import argparse
import importlib.util
import pathlib


ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("hopfield_hub", ROOT / "scripts" / "hopfield_hub.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_within_0_006_of_the_central_unit(tmp_path):
    gaps = S.report(argparse.Namespace(records=S.DATA, out=tmp_path))
    assert gaps["grid"] <= 0.006 and gaps["random"] <= 0.006


def test_thirty_draws_per_arm_all_finite():
    have = S.records(S.DATA)
    for arm in S.ARMS:
        recs = [have[f"heldout|{arm}|d{d}"] for d in S.DRAWS]
        assert len(recs) == 30 and all(r["finite"] for r in recs)
