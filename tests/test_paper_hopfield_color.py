"""fig:hopfield-color's selection, rebuilt from the shipped records (no image data needed)."""

import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import hopfield_color as S                               # noqa: E402
from support.hopfield import color as C                 # noqa: E402

PICKS = {("mnist14", "gaussian"): (0.8, 0.35, 10.0, False),
         ("mnist14", "erase"): (0.0005, 0.2, 10.0, False),
         ("cifar16", "gaussian"): (0.05, 0.5, 10.0, False),
         ("cifar16", "erase"): (0.0005, 0.2, 10.0, False)}


def test_the_anchor_constants_are_tuned_per_corruption():
    recs = S.load(S.DATA)
    for name, fam, lev, stage in C.CONTEXTS:
        assert C.select(recs, stage, name, fam, lev) == PICKS[(name, fam)]
    for lib in ("mnist14", "cifar16"):
        assert PICKS[(lib, "gaussian")] != PICKS[(lib, "erase")]


def test_picks_interior_and_settled():
    """No pick sits on an outer edge of its (extended) grid below 0.995 rank recall, and running
    phase 2 at least three times as long changes no read-out."""
    recs = S.load(S.DATA)
    for name, fam, lev, stage in C.CONTEXTS:
        pk = PICKS[(name, fam)]
        cells = C.cells_for(recs, stage, name, fam, lev)
        ws, cs = [c[0] for c in cells], [c[1] for c in cells]
        rank = S._rec(recs, name, stage, fam, lev, pk, "rank")
        on_edge = pk[0] in (min(ws), max(ws)) or pk[1] in (min(cs), max(cs))
        assert not (on_edge and statistics.fmean(rank["exact8"]) < 0.995), (name, fam)
        rep = S._rec(recs, name, stage, fam, lev, pk, "report")
        x3 = S._rec(recs, name, stage, fam, lev, pk, "report_x3")
        n = min(len(rep["exact_cues"]), len(x3["exact_cues"]))
        assert rep["exact_cues"][:n] == x3["exact_cues"][:n]
