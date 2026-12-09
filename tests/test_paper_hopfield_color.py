"""fig:hopfield-color's selection, rebuilt from the records in data/ (no image data needed)."""

import argparse
import statistics

import hopfield_color as S
from support import harness as H
from support.hopfield import color as C


def test_the_anchor_constants_are_tuned_per_corruption():
    recs = H.records(S.DATA, "records")
    for name, fam, lev in C.CONTEXTS:
        assert C.select(recs, name, fam, lev) == (C.PICKS[(name, fam)], [])
    for lib in ("mnist14", "cifar16"):
        assert C.PICKS[(lib, "gaussian")] != C.PICKS[(lib, "erase")]


def test_select_from_scratch_lands_on_the_picks(tmp_path, monkeypatch):
    """The select stage from no records, every job served from data/: it asks only for stored
    records, each once, and ends on the four picks."""
    recs = H.records(S.DATA, "records")
    asked = []

    def serve(j):
        asked.append(S._key(j))
        return recs[asked[-1]]

    monkeypatch.setattr(S, "_job", serve)
    S.select(argparse.Namespace(out=tmp_path, workers=1))
    assert len(set(asked)) == len(asked) and set(asked) <= set(recs)
    have = H.load(tmp_path / "records.jsonl")
    for name, fam, lev in C.CONTEXTS:
        assert C.select(have, name, fam, lev) == (C.PICKS[(name, fam)], [])


def test_picks_interior_and_settled():
    """No pick sits on an outer edge of its (extended) grid below 0.995 rank recall, and running
    phase 2 at least three times as long changes no read-out."""
    recs = H.records(S.DATA, "records")
    for name, fam, lev in C.CONTEXTS:
        pk = C.PICKS[(name, fam)]
        cells = C.cells_for(recs, name, fam, lev)
        ws, cs = [c[0] for c in cells], [c[1] for c in cells]
        rank = S._rec(recs, name, fam, lev, pk, "rank")
        on_edge = pk[0] in (min(ws), max(ws)) or pk[1] in (min(cs), max(cs))
        assert not (on_edge and statistics.fmean(rank["exact8"]) < 0.995), (name, fam)
        rep = S._rec(recs, name, fam, lev, pk, "report")
        x3 = S._rec(recs, name, fam, lev, pk, "report_x3")
        n = min(len(rep["exact_cues"]), len(x3["exact_cues"]))
        assert rep["exact_cues"][:n] == x3["exact_cues"][:n]
