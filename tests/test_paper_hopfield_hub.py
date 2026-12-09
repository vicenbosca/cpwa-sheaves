"""Appendix E.5, distributed hub: "within 0.006 of the central-unit sheaf at 4, 7 and 10
flipped pixels", for springs along the grid and along the rewired graph."""

import argparse

import hopfield_hub as S
from support import harness as H


def test_within_0_006_of_the_central_unit(tmp_path):
    gaps = S.report(argparse.Namespace(records=S.DATA, out=tmp_path))
    assert gaps["grid"] <= 0.006 and gaps["random"] <= 0.006


def test_thirty_draws_per_arm_all_finite():
    have = H.records(S.DATA, "heldout")
    for arm in S.ARMS:
        recs = [have[f"heldout|{arm}|d{d}"] for d in S.DRAWS]
        assert len(recs) == 30 and all(r["finite"] for r in recs)
