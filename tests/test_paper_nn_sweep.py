"""Appendix D.1-D.3 as printed in the paper, rebuilt from the recorded runs."""

import argparse
import math
import pathlib

import pytest

import nn_sweep
from support import harness as H
from support.nn import tables as T

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "nn" / "sweep"
REG1, REG2 = ("regression", "1H"), ("regression", "2H")
CLS1, CLS2 = ("classification", "1H"), ("classification", "2H")

# tab:nn-hyper: (eta_A, eta) per sheaf arm (Momentum's eta in the moving-average form) and
# the control's Adam learning rate
HYPER = {REG1: {"gd": (0.15, 0.5), "momentum": (0.15, 0.15), "rmsprop": (0.5, 2.5e-4),
                "adam": (0.5, 1e-3), "backprop": 0.1},
         REG2: {"gd": (0.3, 0.3), "momentum": (0.3, 0.1), "rmsprop": (0.3, 2e-3),
                "adam": (0.3, 6e-4), "backprop": 0.03},
         CLS1: {"gd": (0.5, 1.5), "momentum": (0.5, 1.5), "rmsprop": (0.5, 1e-3),
                "adam": (0.5, 1e-3), "backprop": 3e-3},
         CLS2: {"gd": (0.3, 1.0), "momentum": (0.3, 1.0), "rmsprop": (0.3, 2e-3),
                "adam": (0.3, 2e-3), "backprop": 3e-3}}

# tab:nn-results, units of 1e-2: (median, q25, q75, bold)
RESULTS = {
    REG1: {"gd": (0.8, 0.7, 1.0, False), "momentum": (1.2, 1.1, 1.4, False),
           "rmsprop": (0.4, 0.3, 0.4, True), "adam": (0.3, 0.2, 0.4, True),
           "backprop": (0.3, 0.2, 0.4, True)},
    REG2: {"gd": (1.7, 1.3, 2.2, False), "momentum": (2.3, 1.8, 3.4, False),
           "rmsprop": (1.1, 0.9, 1.4, False), "adam": (1.1, 0.9, 1.3, False),
           "backprop": (0.6, 0.4, 0.8, True)},
    CLS1: {"gd": (6.0, 5.6, 6.4, True), "momentum": (6.1, 5.7, 6.4, True),
           "rmsprop": (6.2, 6.0, 6.6, True), "adam": (6.0, 5.7, 6.4, True),
           "backprop": (6.1, 5.7, 6.3, True)},
    CLS2: {"gd": (6.3, 5.8, 7.2, True), "momentum": (6.4, 5.9, 7.1, True),
           "rmsprop": (6.4, 5.7, 7.3, True), "adam": (6.2, 5.7, 7.3, True),
           "backprop": (6.0, 5.7, 6.8, True)}}


@pytest.fixture(scope="module")
def res():
    have = H.load(DATA / "regression.jsonl.gz") | H.load(DATA / "classification.jsonl.gz")
    return T.results(have)


def test_tab_nn_hyper():
    got = T.hyper()
    for col, row in HYPER.items():
        for arm, want in row.items():
            g = got[col][arm]
            if arm == "backprop":
                assert math.isclose(g, want)
            else:
                assert math.isclose(g[0], want[0]) and math.isclose(g[1], want[1]), (col, arm)


def test_tab_nn_results(res):
    for col, rows in RESULTS.items():
        assert all(res[col]["rows"][a]["n"] == 30 for a in rows)
        for arm, (med, lo, hi, bold) in rows.items():
            assert T.printed(res[col]["rows"][arm]) == (med, lo, hi), (col, arm)
            assert (arm in res[col]["bold"]) == bold, (col, arm)


def wins(res, col, a, b):
    """Seeds on which arm a has the lower test score than arm b, and the p-value."""
    wa, _, n, p = T.find_pair(res, *col, a, b)
    assert n == 30
    return wa, p


def test_regression_counts(res):
    # one hidden layer
    for a in ("adam", "rmsprop"):
        for b in ("gd", "momentum"):
            assert wins(res, REG1, a, b)[0] == 30
    assert wins(res, REG1, "adam", "rmsprop")[0] == 24
    w, p = wins(res, REG1, "adam", "backprop")
    assert w == 17 and p >= 0.05
    w, p = wins(res, REG1, "backprop", "rmsprop")
    assert w == 18 and p >= 0.05
    # two hidden layers
    assert wins(res, REG2, "adam", "gd")[0] == 28 and wins(res, REG2, "rmsprop", "gd")[0] == 28
    assert wins(res, REG2, "adam", "rmsprop")[1] >= 0.05
    for arm in ("gd", "momentum", "rmsprop", "adam"):
        w, p = wins(res, REG2, "backprop", arm)
        assert w >= 21 and p < 0.05
    # Momentum worse than gradient descent
    assert wins(res, REG1, "gd", "momentum")[0] == 28
    assert wins(res, REG2, "gd", "momentum")[0] == 26


def test_classification_counts(res):
    resolved = {col: [(p["a"], p["b"]) for p in res[col]["pairs"] if p["resolved"]]
                for col in (CLS1, CLS2)}
    assert resolved[CLS1] == [("rmsprop", "adam")] and resolved[CLS2] == []
    assert wins(res, CLS1, "adam", "rmsprop")[0] == 24
    for col in (CLS1, CLS2):
        rows = res[col]["rows"]
        assert all(round(rows[a]["acc"], 2) == 0.97 or round(rows[a]["acc"], 2) == 0.98
                   for a in rows)
        meds = [r["median"] for r in rows.values()]
        assert max(meds) - min(meds) <= 0.004


def test_selection_replays_from_the_records(tmp_path):
    """rank, screen and report over a copy of the records train nothing and give the
    recorded picks."""
    assert nn_sweep.replay(argparse.Namespace(out=tmp_path, records=DATA, arc="both"))
