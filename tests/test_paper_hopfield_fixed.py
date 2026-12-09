"""The fixed-stalk sheaf's claims in Appendix E.5, rebuilt from the records in data/."""

import argparse

import pytest

import hopfield_fixed as S
from support import harness as H
from support.hopfield import fixed as FX
from support.hopfield.capacity import library

pytestmark = pytest.mark.skipif(not S.CENTRAL.exists(),
                                reason="needs data/hopfield/capacity/summary.json")


@pytest.fixture(scope="module")
def held():
    return S.held_out(S.DATA, S.CENTRAL)


def test_selected_once_at_p128():
    sel = H.records(S.DATA, "selection")
    _, screened, _, pk, need = FX.select(S.candidates(), sel)
    assert not need and len(screened) == 3
    # g convex2, theta .45, rho .5, lam .1, omega 1.5, cap .4, zeta1 1.5
    assert pk == FX.SINGLE


def test_above_the_central_unit_at_64_and_128_below_from_512(held):
    for P, sign in ((64, 1), (128, 1), (512, -1), (1024, -1)):
        r = held[P]
        diff = [a - b for a, b in zip(r["recall"], r["central"])]
        p, wins, losses = H.sign_test(diff)
        assert p < 0.05 and (wins > losses) == (sign > 0), P


def test_the_hollow_marker_at_512(held):
    """'On average 13 of every 100 read-outs change when the second phase runs ten times
    longer' -- the only P where the read-outs are not settled."""
    assert round(100 * held[512]["changed_share"]) == 13
    assert [P for P, r in held.items() if not r["valid"]] == [512]


def test_two_p_hidden_units_and_g_invertible_on_every_library(tmp_path):
    """G is invertible on all 245 libraries the sheaf ran on (the storage stage, ~10 s)."""
    for P in FX.PS:
        assert FX.make(library(P, FX.HELDOUT[0]), FX.SINGLE).hidden_units() == 2 * P
    rows = S.storage(argparse.Namespace(out=tmp_path))
    assert sum(r["libraries"] for r in rows.values()) == 245
    assert min(r["smallest"] for r in rows.values()) > 0.1
