"""tab:nn-beyond (Appendix D.4), rebuilt from the shipped records in data/nn/beyond/."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import nn_beyond as S  # noqa: E402
from support.nn import beyond as B  # noqa: E402

DATA = ROOT / "data" / "nn" / "beyond"

# The table as printed: eta_A, eta (x 1e-3), joint, backprop (x 1e-3), ratio, and which
# of the two entries is bold (the winner of a resolved comparison, else both). The two
# rows of RESELECTED replace it where every control is chosen by the one protocol.
PRINTED = {
    "1H25": ("0.68", "1", "3.12", "3.30", "1.19", True, True),
    "D2": ("0.51", "0.3", "3.85", "3.09", "1.57", True, True),
    "D3": ("0.47", "0.1", "3.60", "3.24", "1.15", True, True),
    "D4": ("0.49", "0.1", "3.13", "2.89", "1.09", True, True),
    "W5": ("0.16", "3", "68.5", "38.8", "1.25", False, True),
    "W10": ("0.60", "1", "24.5", "14.1", "1.66", False, True),
    "W50": ("0.89", "3", "2.67", "1.39", "1.77", False, True),
    "W100": ("0.69", "0.3", "2.37", "1.24", "2.04", False, True),
    "I5": ("0.70", "3", "40.8", "25.2", "1.52", False, True),
    "I10": ("0.68", "3", "88.7", "102.7", "0.74", True, True),
    "M300": ("0.78", "3", "2.09", "2.50", "0.77", True, True),
    "M1200": ("0.51", "0.3", "1.74", "1.25", "1.43", False, True),
    "1H30": ("0.51", "1", "4.17", "1.31", "3.19", False, True),
    "2H": ("0.36", "1", "13.66", "7.8", "1.59", False, True),
    "C3_1H": ("0.53", "3", "239", "243", "0.981", True, False),
    "C3_2H": ("0.27", "1", "254", "256", "0.985", True, True),
    "C4_1H": ("0.54", "3", "277", "280", "0.980", True, True),
    "C4_2H": ("0.49", "1", "299", "298", "0.991", True, True),
}
# Controls chosen by the one selection protocol; the printed table has backprop 38.8 and
# 14.1, ratios 1.25 and 1.66, both resolved for backprop.
RESELECTED = {
    "W5": ("0.16", "3", "68.5", "52.1", "1.22", True, True),
    "W10": ("0.60", "1", "24.5", "18.7", "1.34", True, True),
}
TABLE = PRINTED | RESELECTED


def prints_as(printed, value):
    """Does `value` print as `printed`, at the decimals `printed` was given with?"""
    dec = len(printed.split(".")[1]) if "." in printed else 0
    return f"{value:.{dec}f}" == printed


@pytest.fixture(scope="module")
def rows():
    rec = B.Records(read=[DATA], quiet=True)
    return B.table_rows(rec, B.load_json(DATA / "picks.json"))


def test_every_printed_entry(rows):
    assert [r["arch"] for r in rows] == list(TABLE)
    for r in rows:
        eta_A, eta, joint, bp, ratio, bold_j, bold_b = TABLE[r["arch"]]
        assert prints_as(eta_A, r["eta_A"]), r["arch"]
        assert prints_as(eta, r["eta"] * 1e3), r["arch"]
        assert prints_as(joint, r["joint"] * 1e3), r["arch"]
        assert prints_as(bp, r["backprop"] * 1e3), r["arch"]
        assert prints_as(ratio, r["ratio"]), r["arch"]
        assert r["bold"] == (bold_j, bold_b), r["arch"]
        assert r["n"] == 12 and not r["joint_bad"] and not r["backprop_bad"], r["arch"]


def test_text_of_d4(rows):
    """Backprop wins at widths 50 and 100, at d = 5 and at 1200 points, and on the saddle,
    whose ratio is the largest, 3.19; joint diffusion wins at [2,25,3]; nothing else
    resolves, depth 1-4 and widths 5 and 10 included."""
    won = {r["arch"]: r["bold"] for r in rows if r["verdict"] == "RESOLVED"}
    assert won == {"W50": (False, True), "W100": (False, True), "I5": (False, True),
                   "M1200": (False, True), "1H30": (False, True), "2H": (False, True),
                   "C3_1H": (True, False)}
    assert max(rows, key=lambda r: r["ratio"])["arch"] == "1H30"


def test_every_selection_replays_from_the_records():
    derived, stored = S.replay(DATA)
    assert S.compare_picks(derived, stored) == []


def test_every_control_is_interior():
    picks = B.load_json(DATA / "picks.json")["control"]
    assert all(p["interior"] for rows in picks.values() for p in rows.values())
