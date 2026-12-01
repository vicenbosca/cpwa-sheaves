"""The digit memory's selection and held-out numbers as printed, rebuilt from the shipped
records (main text, sssec:hopfield-results; Appendix E.2)."""

import importlib.util
import math
import pathlib

import pytest

from support import harness as H
from support.hopfield import selection as SEL

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "hopfield" / "digits"
_spec = importlib.util.spec_from_file_location("hopfield_digits", ROOT / "scripts" / "hopfield_digits.py")
HD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HD)


@pytest.fixture(scope="module")
def heldout():
    return HD.numbers(list(H.load(DATA / "heldout.jsonl.gz").values()))


def test_selection_picks_the_paper_constants():
    """The rule replayed on the shipped records: two valid cells, pick omega 1.5, c 0.35."""
    have = H.load(DATA / "selection.jsonl.gz")
    short, rows, pick = HD.select(have)
    screened = {(r["kappa"], r["capf"]) for r in have.values() if r["band"] == "screen"}
    assert {(c["kappa"], c["capf"]) for c in short} == screened and len(short) == 6
    valid = {(SEL.S * r["cell"]["kappa"], r["cell"]["capf"]) for r in rows if r["valid"]}
    assert valid == {(1.5, 0.35), (SEL.S * 0.175, 0.35)}
    assert (SEL.S * pick["kappa"], pick["capf"]) == (1.5, 0.35)


def test_within_0011_of_nearest_and_below_it(heldout):
    assert round(heldout["max_gap"], 3) == 0.011 and heldout["below"]


def test_nearest_resolved_at_3_4_5_7(heldout):
    assert heldout["nearest_resolved"] == [3, 4, 5, 7]


def test_classical_rules(heldout):
    assert round(heldout["projection"][1], 2) == 0.92
    assert round(heldout["projection"][10], 2) == 0.15
    assert heldout["hebbian_fixed"] == 0 and heldout["hebbian_max"] == 0.0


def test_committed_last_change_and_continuation(heldout):
    c = heldout["committed"]
    assert (round(c[4], 3), round(c[7], 3), round(c[10], 3)) == (0.960, 0.808, 0.461)
    assert heldout["committed_other"] == 0
    assert heldout["last"] == 1288
    assert round(math.log10(heldout["changed10"] / heldout["cues"])) == -4   # about 1 in 10^4


def test_heat_flow_row(heldout):
    """The heat-flow row of tab:hopfield-dynamics is these runs: 0.995 pooled over 1-3
    flips, 0.976 / 0.879 / 0.690 at 4 / 7 / 10, 0.899 over 1-10."""
    st = heldout["stats"]
    mean = lambda ms: sum(st[m]["heat"]["mean"] for m in ms) / len(ms)  # noqa: E731
    assert round(mean((1, 2, 3)), 3) == 0.995
    assert [round(st[m]["heat"]["mean"], 3) for m in (4, 7, 10)] == [0.976, 0.879, 0.690]
    assert round(mean(range(1, 11)), 3) == 0.899
