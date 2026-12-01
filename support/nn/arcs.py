"""The two arcs of the paper, as runnable jobs: what to train, and what to score.

Everything task-specific lives here -- the data, the edge cost, the loss the curve
reports, and how one run turns into one number. The stages that search over these are
generic and live in `stages.py`; the protocol they follow is in `protocol.py`.

A job is a tuple so it is picklable and hashable, and `key` turns it into the string a
JSONL record is resumed by. `steps` and `every` are IN the key: for the classification
criterion the stop is only ever located to the nearest record, so a run recorded at a
different resolution is a different measurement -- and a smoke run at 100 steps must not
land on top of a real one.
"""

from __future__ import annotations

import time

from .. import harness as H
from . import protocol as P


# ------------------------------------------------------------------------------ jobs

def job(arc, arch, method, hidden_mult, map_mult, seed, steps=None, every=None):
    """One joint-dynamics run: a grid cell at a seed."""
    spec = P.ARCS[arc]
    return ("joint", arc, arch, method, float(hidden_mult), float(map_mult), int(seed),
            int(spec["steps"] if steps is None else steps),
            int(spec["every"] if every is None else every))


def bp_job(arc, arch, lr, seed, steps=None, every=None):
    """One control run: backprop on the same network at a learning rate."""
    spec = P.ARCS[arc]
    return ("bp", arc, arch, float(lr), int(seed),
            int(spec["steps"] if steps is None else steps),
            int(spec["every"] if every is None else every))


def arm_job(arc, arch, method, cellspec, seed, **kw):
    """The job for whichever arm `method` names, given its cell."""
    if method == P.CONTROL:
        return bp_job(arc, arch, cellspec[0], seed, **kw)
    return job(arc, arch, method, cellspec[0], cellspec[1], seed, **kw)


def key(j):
    """Everything that changes a run's numbers, and nothing else."""
    if j[0] == "joint":
        _, arc, arch, method, hm, mm, seed, steps, every = j
        return f"joint|{arc}|{arch}|{method}|{hm:g}|{mm:g}|{seed}|{steps}|{every}"
    _, arc, arch, lr, seed, steps, every = j
    return f"bp|{arc}|{arch}|{lr:g}|{seed}|{steps}|{every}"


# ------------------------------------------------------------------------------ data

_DATA = {}


def data(arc):
    """(train/test 4-tuple, validation 2-tuple or None). One draw, cached per process.

    Both arcs draw once at the generators' own default seed, which is what the paper
    does: across the sweep the INITIALIZATION varies and the data does not, so a spread
    over seeds is a spread over initializations.
    """
    if arc not in _DATA:
        from ..tasks import circular_data, paraboloid, regression_data
        if arc == "regression":
            _DATA[arc] = (regression_data(paraboloid, n_train=300, n_test=100), None)
        else:
            # one pool of 600 halved into the training set and the split the early stop
            # is chosen on, plus 500 held back to report on
            pool = circular_data(noise=0.25, n_train=600, n_test=500)
            X, Y = pool[0], pool[1]
            _DATA[arc] = ((X[:300], Y[:300], pool[2], pool[3]), (X[300:], Y[300:]))
    return _DATA[arc]


def _cost(arc, dims):
    """The edge costs. Classification prices its OUTPUT edge with cross-entropy."""
    if arc == "regression":
        return None
    from sheaf import CrossEntropyLoss
    return {len(dims) - 2: CrossEntropyLoss("sigmoid")}


# ------------------------------------------------------------------------- scoring

def _finite(*curves):
    return all(v is not None and v == v and abs(v) != float("inf")
               for c in curves for v in c)


def _status(hist, keys):
    """"ok", or why not. A loss past DIVERGED is not slow, it is gone."""
    curves = [hist[k] for k in keys if k in hist]
    if not _finite(*curves):
        return "nan"
    if any(v > P.DIVERGED for c in curves for v in c):
        return "diverged"
    return "ok"


def _r6(v):
    """Six significant digits, and None for anything not finite -- JSON has no NaN."""
    if v is None or v != v or abs(v) == float("inf"):
        return None
    return float(f"{v:.6g}")


def _curves(hist, keys):
    return {f"{k}_curve": [_r6(v) for v in hist[k]] for k in keys if k in hist}


def early_stop(hist):
    """(test loss at the validation minimum, the step it happened at).

    Chosen on the validation split and read on the test split, so the number reported is
    never a minimum over the split it is reported on.
    """
    k = min(range(len(hist["val"])), key=lambda i: hist["val"][i])
    return hist["test"][k], hist["step"][k]


# ------------------------------------------------------------------------- the runner

def run_one(j):
    """Train one configuration and return its record. The worker entry point."""
    from sheaf.network import backprop_curve, bce, forward, train_curve
    spec = P.ARCS[j[1]]
    arc, arch = j[1], j[2]
    dims, dt = spec["archs"][arch]
    train_test, val = data(arc)
    loss = bce if arc == "classification" else None
    steps, every = j[-2], j[-1]
    t0 = time.perf_counter()

    if j[0] == "bp":
        lr, seed = j[3], j[4]
        rates = {"optimizer": P.CONTROL_OPT, "lr": lr}
        make = lambda n: backprop_curve(dims, n, train_test, lr=lr, seed=seed,
                                        every=every, loss=loss, val=val)
    else:
        method, hm, mm, seed = j[3], j[4], j[5], j[6]
        stalk, map_lr = P.absolute_rates(dt, hm, mm)
        rates = {"optimizer": method, "stalk": stalk, "map_lr": map_lr,
                 "hidden_mult": hm, "map_mult": mm}
        M = train_test[0].shape[0]
        # train_joint descends the MEAN pattern energy, so a pattern's own gradient
        # arrives divided by M; multiplying it back makes `stalk` the per-pattern rate
        make = lambda n: train_curve(dims, n, train_test, hidden_optimizer="gd",
                                     hidden_lr=stalk * M, map_optimizer=method,
                                     map_lr=map_lr, map_hparams=P.MAP_HPARAMS[method],
                                     cost=_cost(arc, dims), loss=loss, seed=seed,
                                     every=every, val=val)

    # `arm` is stored because `optimizer` cannot carry it: the control writes "adam" there,
    # the same string the adam METHOD writes, so without this only the key tells them apart
    arm = P.CONTROL if j[0] == "bp" else j[3]
    rec = {"key": key(j), "arc": arc, "arch": arch, "arm": arm, "seed": j[-3], **rates}
    try:
        _, hist = make(steps)
    except (RuntimeError, ValueError) as exc:
        return rec | {"status": "error", "error": str(exc)[:200],
                      "seconds": _r6(time.perf_counter() - t0)}

    keys = ("train", "test", "val") if val is not None else ("train", "test")
    rec |= {"status": _status(hist, keys), "step": hist["step"],
            "train": _r6(hist["train"][-1]), "test": _r6(hist["test"][-1]),
            **_curves(hist, keys)}

    if spec["early_stop"] and rec["status"] == "ok":
        ce, at = early_stop(hist)
        # the model AT the stop, from a second run truncated there: deterministic given
        # the seed, so it is the same trajectory cut short rather than a fresh one
        sh, _ = make(max(at, 1))
        X, Y = train_test[2], train_test[3]
        acc = ((forward(sh, X).detach() > 0).double() == Y).double().mean().item()
        rec |= {"score": _r6(ce), "stop": int(at), "acc": _r6(acc),
                "climb": _r6(hist["test"][-1] / ce if ce else None)}
    else:
        rec["score"] = rec["test"]
        if not spec["early_stop"]:
            # the collapse reference for a regression run: a network that never beat
            # predicting the training mean did not learn anything
            Y = train_test[1]
            rec["baseline"] = _r6(float(Y.var(unbiased=False).item()))
    rec["seconds"] = _r6(time.perf_counter() - t0)
    return rec


def collapsed(rec):
    """Did this run fail to learn, without failing outright?

    Two shapes, one per arc. With an early stop, a validation minimum at the first record
    means the run never improved on its initialization. Without one, a final training loss
    no better than the variance of the targets means the same thing.
    """
    if rec.get("status") != "ok":
        return False
    if rec.get("stop") is not None:
        # the run's OWN first recorded step, not the arc's nominal interval: a probe run
        # at a different resolution must be judged against what it actually sampled
        step = rec.get("step") or []
        first = step[1] if len(step) > 1 else P.ARCS[rec["arc"]]["every"]
        return H.degenerate(rec, first_record=first, min_acc=P.COLLAPSED_ACC)
    base, train = rec.get("baseline"), rec.get("train")
    return base is not None and train is not None and train >= base
