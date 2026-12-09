"""The two tasks of Appendix D.1-D.3 as jobs: the data, the edge costs, and the record of a run.

A job is a tuple, so it can be pickled and hashed; `key` gives the string its JSONL record is
stored under, the budget and the recording interval included.
"""

from __future__ import annotations

import time

from .. import harness as H
from . import protocol as P


# ------------------------------------------------------------------------------ jobs

def job(arc, arch, method, hidden_mult, map_mult, seed):
    """A joint-diffusion run: a grid cell at a seed."""
    spec = P.ARCS[arc]
    return ("joint", arc, arch, method, float(hidden_mult), float(map_mult), int(seed),
            int(spec["steps"]), int(spec["every"]))


def bp_job(arc, arch, lr, seed):
    """A backpropagation run at a learning rate."""
    spec = P.ARCS[arc]
    return ("bp", arc, arch, float(lr), int(seed), int(spec["steps"]), int(spec["every"]))


def arm_job(arc, arch, arm, cell, seed):
    """The job of any arm at its cell (see protocol.cells)."""
    if arm == P.CONTROL:
        return bp_job(arc, arch, cell[0], seed)
    return job(arc, arch, arm, cell[0], cell[1], seed)


def key(j):
    if j[0] == "joint":
        _, arc, arch, method, hm, mm, seed, steps, every = j
        return f"joint|{arc}|{arch}|{method}|{hm:g}|{mm:g}|{seed}|{steps}|{every}"
    _, arc, arch, lr, seed, steps, every = j
    return f"bp|{arc}|{arch}|{lr:g}|{seed}|{steps}|{every}"


# ------------------------------------------------------------------------------ data

_DATA = {}


def data(arc):
    """(train/test 4-tuple, validation pair or None), one draw per process at the data
    generators' default seed: across seeds only the initialization changes."""
    if arc not in _DATA:
        from ..tasks import circular_data, paraboloid, regression_data
        if arc == "regression":
            _DATA[arc] = (regression_data(paraboloid, n_train=300, n_test=100), None)
        else:
            # 600 points halved into training and validation, 500 test points
            pool = circular_data(noise=0.25, n_train=600, n_test=500)
            X, Y = pool[0], pool[1]
            _DATA[arc] = ((X[:300], Y[:300], pool[2], pool[3]), (X[300:], Y[300:]))
    return _DATA[arc]


def _cost(arc, dims):
    """The edge costs: squared everywhere, cross-entropy on the classification output edge."""
    if arc == "regression":
        return None
    from sheaf import CrossEntropyLoss
    return {len(dims) - 2: CrossEntropyLoss("sigmoid")}


# ------------------------------------------------------------------------ records

def r6(v):
    """Six significant digits, and None for anything not finite (JSON has no NaN)."""
    if v is None or v != v or abs(v) == float("inf"):
        return None
    return float(f"{v:.6g}")


def outcome(hist):
    """The record fields of a finished run: its status ("ok", "nan" for a non-finite loss,
    "diverged" for one above protocol.DIVERGED), the recorded steps, the final train and
    test losses, and the train, test and (if recorded) validation curves."""
    keys = [k for k in ("train", "test", "val") if k in hist]
    values = [v for k in keys for v in hist[k]]
    if not all(v is not None and v == v and abs(v) != float("inf") for v in values):
        status = "nan"
    elif any(v > P.DIVERGED for v in values):
        status = "diverged"
    else:
        status = "ok"
    return {"status": status, "step": hist["step"], "train": r6(hist["train"][-1]),
            "test": r6(hist["test"][-1]),
            **{f"{k}_curve": [r6(v) for v in hist[k]] for k in keys}}


def early_stop(hist):
    """(test loss at the validation minimum, its step)."""
    k = min(range(len(hist["val"])), key=lambda i: hist["val"][i])
    return hist["test"][k], hist["step"][k]


# ------------------------------------------------------------------------- the runner

def make_run(j):
    """(run, rates): run(n) trains the job's network for n steps and returns (sheaf, hist);
    rates are the record's rate fields."""
    from sheaf.network import backprop_curve, bce, train_curve
    arc, arch = j[1], j[2]
    dims, dt = P.ARCS[arc]["archs"][arch]
    train_test, val = data(arc)
    loss = bce if arc == "classification" else None
    seed, every = j[-3], j[-1]
    if j[0] == "bp":
        lr = j[3]
        return ((lambda n: backprop_curve(dims, n, train_test, optimizer=P.CONTROL_OPT, lr=lr,
                                          seed=seed, every=every, loss=loss, val=val)),
                {"optimizer": P.CONTROL_OPT, "lr": lr})
    method, hm, mm = j[3], j[4], j[5]
    stalk, map_lr = P.absolute_rates(dt, hm, mm)
    M = train_test[0].shape[0]
    # train_joint descends the mean energy over the M patterns, so hidden_lr is M x the
    # per-pattern step
    return ((lambda n: train_curve(dims, n, train_test, hidden_optimizer="gd",
                                   hidden_lr=stalk * M, map_optimizer=method, map_lr=map_lr,
                                   map_hparams=P.MAP_HPARAMS[method], cost=_cost(arc, dims),
                                   loss=loss, seed=seed, every=every, val=val)),
            {"optimizer": method, "stalk": stalk, "map_lr": map_lr, "hidden_mult": hm,
             "map_mult": mm})


def run_one(j):
    """Train one job and return its record (the worker entry point)."""
    from sheaf.network import forward
    arc = j[1]
    train_test, _ = data(arc)
    make, rates = make_run(j)
    t0 = time.perf_counter()
    rec = {"key": key(j), "arc": arc, "arch": j[2], "seed": j[-3], **rates}
    try:
        _, hist = make(j[-2])
    except (RuntimeError, ValueError) as exc:
        return rec | {"status": "error", "error": str(exc)[:200],
                      "seconds": r6(time.perf_counter() - t0)}
    rec |= outcome(hist)
    early = P.ARCS[arc]["early_stop"]
    if early and rec["status"] == "ok":
        ce, at = early_stop(hist)
        # the network at the stop: the same run, cut there
        sh, _ = make(max(at, 1))
        X, Y = train_test[2], train_test[3]
        acc = ((forward(sh, X).detach() > 0).double() == Y).double().mean().item()
        rec |= {"score": r6(ce), "stop": int(at), "acc": r6(acc),
                "climb": r6(hist["test"][-1] / ce if ce else None)}
    else:
        rec["score"] = rec["test"]
        if not early:
            # the variance of the training targets, which `collapsed` compares against
            rec["baseline"] = r6(float(train_test[1].var(unbiased=False).item()))
    rec["seconds"] = r6(time.perf_counter() - t0)
    return rec


def collapsed(rec):
    """A run that finished without learning: on classification, its validation minimum is
    at or before the first record after step 0, or its accuracy at the stop is below
    protocol.COLLAPSED_ACC; on regression, its final training MSE is not below the variance
    of the training targets (the record's "baseline")."""
    if rec.get("status") != "ok":
        return False
    if rec.get("stop") is not None:
        return H.degenerate(rec, first_record=rec["step"][1], min_acc=P.COLLAPSED_ACC)
    base, train = rec.get("baseline"), rec.get("train")
    return base is not None and train is not None and train >= base
