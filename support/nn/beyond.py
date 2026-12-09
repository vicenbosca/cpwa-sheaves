"""Appendix D.4: joint diffusion on further tasks and networks, against tuned backpropagation.

One method throughout: gradient descent on the stalks at a per-pattern step eta_A, Adam
(betas 0.9, 0.99) on the maps at step eta. The control is the same network trained by
backpropagation with Adam. Eighteen networks (`ROWS`), on four tasks (`ARCS`):

    depth     paraboloid, [2,25,1] to four hidden layers of 25, and widths 5 to 100
    variants  inputs of width 5 and 10 (target 2 mean(x^2) - 2/3), and [2,30,1] on 300
              or 1200 training points drawn from one nested pool with one test split
    saddle    x1^2 - x2^2 + sin(2 x1) / 2 on [2,30,1] and [2,10,8,1]
    blobs     K = 3, 4 classes of two antipodal Gaussian lobes each, softmax cross-entropy
              on the output edge, 300 / 600 / 600 train / validation / test

Regression runs 20000 steps and is scored by the final test MSE; classification runs 2000
steps, records every 20, and is scored by the test cross-entropy at the step of lowest
validation cross-entropy (accuracy at that step from a second run truncated there).

Seeds: rank 5000-5002, screen 5100-5111, report 5200-5211, all initialization seeds (the
data are one draw per network). A chosen cell must also be usable on seeds 42-44.

The stalk step is a fraction of the network's stability limit 2 / lambda_max, where
lambda_max is the largest eigenvalue of the Hessian of the training energy in the hidden
stalks (input and output pinned), taken at the forward pass of each of the first 32
training inputs, the maximum over them, and the median over twelve initializations
(seeds 5300-5311). eta_A = round(fraction x limit, 8).

Selecting eta_A and eta (`search`). Start from the fractions COARSE_FRAC (plus STALK_FRAC
for the networks in an arc's `grid`) and the map steps MAP_ABS. Each round: every cell on
the rank band, ranked by median score among cells usable on all 3 seeds; the best LADDER
on the screen band and the health seeds. A cell passes the screen when no run is unusable
(failed or collapsed), all 12 are recorded, none of the health runs is unusable, and, on
classification, the median training roughness is at most ROUGH_CAP decades. Among passing
cells, those whose median early stop is within the first 80% of the budget win outright;
then the lowest screen median, ladder position breaking ties. If the winner sits on an
edge of either axis, that axis is extended by the next value of FRAC_LADDER / MAP_LADDER
and the round repeats, at most MAX_ROUNDS times. A pick is settled when interior on both.

Selecting the control (`control`), the same for every network. Backpropagation with Adam
(betas 0.9, 0.999); only the step is searched. Every step of CONTROL_LR on the rank band,
ranked by median score among steps usable on all 3 seeds; the best LADDER screened as
above (on regression, every passing step counts as interior). A pick at either end of the
searched steps adds the next value of LR_LADDER beyond it, screened directly on the rank,
screen and health seeds, and the screen repeats over every candidate, at most MAX_ROUNDS
times; a pick is interior when it is at neither end.

Collapse: a regression run whose final training MSE is no lower than the variance of the
training targets; a classification run whose validation minimum is at or before its first
record after step 0, or whose accuracy is below COLLAPSE_ACC[K].

Comparison (`table_rows`): on the report band, per network, the medians of each arm and the
paired comparison of support.harness.paired (joint minus backprop on the raw score): an
exact two-sided sign test with ties dropped, and a 95% percentile bootstrap interval on
the median difference (2000 resamples, random.Random(0)). Resolved when p < 0.05 and the
interval excludes 0. The ratio column is the median of the per-seed ratios joint/backprop.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import time

import torch

from .. import harness as H
from ..tasks import blobs_data, regression_data, saddle
from .arcs import early_stop, outcome, r6

# ----------------------------------------------------------------------- the method

METHOD = "adam"                    # the map flow; the stalks are always plain gd
STALK_FLOW = "gd"
CONTROL = "backprop"
MAP_HPARAMS = {"betas": (0.9, 0.99)}
CONTROL_LR = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

BANDS = {"rank": tuple(range(5000, 5003)),
         "screen": tuple(range(5100, 5112)),
         "report": tuple(range(5200, 5212))}
HEALTH_SEEDS = (42, 43, 44)
CALIB_BAND = tuple(range(5300, 5312))
CALIB_INPUTS = 32

LADDER = 4
ROUGH_CAP = 1.5
COLLAPSE_ACC = {3: 0.50, 4: 0.44}

STALK_FRAC = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.3)
MAP_ABS = {"regression": (0.0003, 0.001, 0.003),
           "multiclass": (0.001, 0.003, 0.01)}
COARSE_FRAC = (0.35, 0.65, 1.0, 1.3, 1.6)
FRAC_LADDER = (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0,
               5.0)
MAP_LADDER = {"regression": (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2),
              "multiclass": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)}
MAX_ROUNDS = 5
LR_LADDER = (1e-5, 3e-5, 1e-4, 3e-4) + CONTROL_LR + (3.0, 10.0)

ARCHS = {
    "1H30": [2, 30, 1], "2H": [2, 10, 8, 1], "1H25": [2, 25, 1],
    "D2": [2, 25, 25, 1], "D3": [2, 25, 25, 25, 1], "D4": [2, 25, 25, 25, 25, 1],
    "W5": [2, 5, 1], "W10": [2, 10, 1], "W50": [2, 50, 1], "W100": [2, 100, 1],
    "I5": [5, 30, 1], "I10": [10, 30, 1],
    "C3_1H": [2, 25, 3], "C3_2H": [2, 10, 8, 3], "C4_1H": [2, 25, 4], "C4_2H": [2, 10, 8, 4],
}
M_ARCHS = {"M300": ("1H30", 300), "M1200": ("1H30", 1200)}
M_POOL = 1200
DEFAULT_M = 300

# `archs`: the reported networks; `grid`: those whose stalk axis starts with STALK_FRAC too.
ARCS = {
    "depth": {"task": "regression", "target": "paraboloid", "grid": ("D3",),
              "archs": ("1H25", "D2", "D3", "D4", "W5", "W10", "W50", "W100"),
              "steps": 20000, "every": 100, "early_stop": False, "reject_rough": False},
    "variants": {"task": "regression", "target": "paraboloid", "grid": (),
                 "archs": ("I5", "I10", "M300", "M1200"),
                 "steps": 20000, "every": 100, "early_stop": False, "reject_rough": False},
    "saddle": {"task": "regression", "target": "saddle", "grid": ("1H30", "2H"),
               "archs": ("1H30", "2H"),
               "steps": 20000, "every": 100, "early_stop": False, "reject_rough": False},
    "blobs": {"task": "multiclass", "target": None,
              "grid": ("C3_1H", "C3_2H", "C4_1H", "C4_2H"),
              "archs": ("C3_1H", "C3_2H", "C4_1H", "C4_2H"),
              "steps": 2000, "every": 20, "early_stop": True, "reject_rough": True},
}

# tab:nn-beyond, in order: (group heading, [(arc, arch, label)])
ROWS = [("Paraboloid, depth", [("depth", "1H25", "[2,25,1]"), ("depth", "D2", "[2,25,25,1]"),
                               ("depth", "D3", "[2,25,25,25,1]"),
                               ("depth", "D4", "[2,25,25,25,25,1]")]),
        ("Paraboloid, width", [("depth", "W5", "[2,5,1]"), ("depth", "W10", "[2,10,1]"),
                               ("depth", "W50", "[2,50,1]"), ("depth", "W100", "[2,100,1]")]),
        ("Wider inputs", [("variants", "I5", "[5,30,1]"), ("variants", "I10", "[10,30,1]")]),
        ("Paraboloid, training points", [("variants", "M300", "[2,30,1], M = 300"),
                                         ("variants", "M1200", "[2,30,1], M = 1200")]),
        ("Saddle", [("saddle", "1H30", "[2,30,1]"), ("saddle", "2H", "[2,10,8,1]")]),
        ("Multiclass, test cross-entropy", [("blobs", "C3_1H", "[2,25,3]"),
                                            ("blobs", "C3_2H", "[2,10,8,3]"),
                                            ("blobs", "C4_1H", "[2,25,4]"),
                                            ("blobs", "C4_2H", "[2,10,8,4]")])]


# ------------------------------------------------------------------------------ data

def paraboloid_nd(X):
    """2 mean(x^2) - 2/3: the paraboloid x1^2 + x2^2 - 2/3 at width 2, O(1) at any width."""
    return 2.0 * (X ** 2).mean(dim=-1, keepdim=True) - 2.0 / 3.0


def dims_for(arch):
    """The layer widths `arch` names, resolving the training-set-size names."""
    if arch in M_ARCHS:
        return ARCHS[M_ARCHS[arch][0]]
    return ARCHS[arch]


def train_size(arch):
    return M_ARCHS[arch][1] if arch in M_ARCHS else DEFAULT_M


_DATA = {}


def data(arc, arch):
    """((X_tr, Y_tr, X_te, Y_te), val or None, test labels or None), one draw per network."""
    ck = (arc, arch)
    if ck in _DATA:
        return _DATA[ck]
    dims = dims_for(arch)
    if ARCS[arc]["task"] == "multiclass":
        _DATA[ck] = blobs_data(dims[-1])
        return _DATA[ck]
    func = saddle if ARCS[arc]["target"] == "saddle" else paraboloid_nd
    if arch in M_ARCHS:
        # M = 300 is the first 300 rows of the M = 1200 training set; the test split is shared
        Xa, Ya, Xb, Yb = regression_data(func, dim=dims[0], n_train=M_POOL, n_test=100)
        m = train_size(arch)
        _DATA[ck] = ((Xa[:m], Ya[:m], Xb, Yb), None, None)
    else:
        _DATA[ck] = (regression_data(func, dim=dims[0], n_train=train_size(arch),
                                     n_test=100), None, None)
    return _DATA[ck]


def cost_for(arc, dims):
    """Classification prices its output edge with softmax cross-entropy."""
    if ARCS[arc]["task"] != "multiclass":
        return None
    from sheaf import CrossEntropyLoss
    return {len(dims) - 2: CrossEntropyLoss("softmax")}


def loss_for(arc):
    """What the recorded curves report: MSE, or the softmax cross-entropy."""
    if ARCS[arc]["task"] != "multiclass":
        return None
    from sheaf import CrossEntropyLoss
    ce = CrossEntropyLoss("softmax")
    return lambda z, y: ce.energy(z, y).mean()


# ------------------------------------------------------------------------------ jobs

def job(arc, arch, stalk, map_lr, seed):
    """One joint-diffusion run: gd stalks at `stalk` per pattern, Adam maps at `map_lr`."""
    spec = ARCS[arc]
    return ("joint", arc, arch, float(stalk), float(map_lr), int(seed),
            int(spec["steps"]), int(spec["every"]))


def bp_job(arc, arch, opt, lr, seed):
    """One control run: backpropagation on the same network."""
    spec = ARCS[arc]
    return ("bp", arc, arch, str(opt), float(lr), int(seed),
            int(spec["steps"]), int(spec["every"]))


def key(j):
    kind, arc, arch = j[0], j[1], j[2]
    if kind == "joint":
        _, _, _, stalk, mlr, seed, steps, every = j
        return f"joint|{arc}|{arch}|{stalk:g}|{mlr:g}|{seed}|{steps}|{every}"
    _, _, _, opt, lr, seed, steps, every = j
    return f"bp|{arc}|{arch}|{opt}|{lr:g}|{seed}|{steps}|{every}"


def make_run(j):
    """(run(n) -> (sheaf, hist), the rates as record fields) for one job."""
    from sheaf.network import backprop_curve, train_curve
    kind, arc, arch = j[0], j[1], j[2]
    dims = dims_for(arch)
    train_test, val, _ = data(arc, arch)
    loss = loss_for(arc)
    seed, every = j[-3], j[-1]
    if kind == "bp":
        opt, lr = j[3], j[4]
        return ((lambda n: backprop_curve(dims, n, train_test, optimizer=opt, lr=lr,
                                          seed=seed, every=every, loss=loss, val=val)),
                {"arm": CONTROL, "optimizer": opt, "lr": lr})
    stalk, map_lr = j[3], j[4]
    M = train_test[0].shape[0]
    # train_joint descends the mean pattern energy, so the per-pattern step is passed as M x
    return ((lambda n: train_curve(dims, n, train_test, hidden_optimizer=STALK_FLOW,
                                   hidden_lr=stalk * M, map_optimizer=METHOD,
                                   map_lr=map_lr, map_hparams=MAP_HPARAMS,
                                   cost=cost_for(arc, dims), loss=loss, seed=seed,
                                   every=every, val=val)),
            {"arm": METHOD, "optimizer": METHOD, "stalk": stalk, "map_lr": map_lr})


def run_one(j):
    """Train one job and return its record (the worker entry point)."""
    from sheaf.network import forward
    arc, arch = j[1], j[2]
    early = ARCS[arc]["early_stop"]
    train_test, _, labels = data(arc, arch)
    steps, every, seed = j[-2], j[-1], j[-3]
    t0 = time.perf_counter()
    make, rates = make_run(j)
    rec = {"key": key(j), "arc": arc, "arch": arch, "dims": dims_for(arch), "seed": seed,
           "steps": steps, "every": every, **rates}
    try:
        _, hist = make(steps)
    except (RuntimeError, ValueError) as exc:
        return rec | {"status": "error", "error": str(exc)[:200],
                      "seconds": r6(time.perf_counter() - t0)}
    rec |= outcome(hist)
    if early and rec["status"] == "ok":
        ce, at = early_stop(hist)
        # the network at the stop, from a second run of the same seed truncated there
        sh_at, _ = make(max(at, 1))
        X = train_test[2]
        acc = (forward(sh_at, X).detach().argmax(-1) == labels).double().mean().item()
        rec |= {"score": r6(ce), "stop": int(at), "acc": r6(acc)}
    else:
        rec["score"] = rec["test"]
        if not early:
            # the variance of the training targets, which `collapsed` compares against
            rec["baseline"] = r6(float(train_test[1].var(unbiased=False).item()))
    rec["seconds"] = r6(time.perf_counter() - t0)
    return rec


def collapsed(rec):
    """A run that finished without learning (see the module docstring)."""
    if rec.get("status") != "ok":
        return False
    if rec.get("stop") is not None:
        return H.degenerate(rec, first_record=rec["every"],
                            min_acc=COLLAPSE_ACC[rec["dims"][-1]])
    base, train = rec.get("baseline"), rec.get("train")
    return base is not None and train is not None and train >= base


# --------------------------------------------------------------------- stability limit

def _forward_state(sheaf, x):
    h = x.reshape(-1)
    state = [h]
    for e in range(sheaf.graph.n_edges):
        h = sheaf.source_maps[e](h)
        state.append(h)
    return state


def training_lmax(sheaf, x):
    """lambda_max of the training energy's Hessian in the hidden stalks, at the forward
    pass of one input: the sheaf Laplacian's block with the input and output removed."""
    L = sheaf.laplacian_matrix(_forward_state(sheaf, x))
    d0, end = sheaf.vertex_dims[0], L.shape[0] - sheaf.vertex_dims[-1]
    return float(torch.linalg.eigvalsh(L[d0:end, d0:end])[-1])


def stability_limit(arc, arch):
    """{"limit": median over CALIB_BAND of 2 / max over the first CALIB_INPUTS training
    inputs of training_lmax, at the initialization of each seed; plus the spread}."""
    from sheaf.network import feedforward_sheaf
    dims = dims_for(arch)
    X = data(arc, arch)[0][0][:CALIB_INPUTS]
    lims = []
    for s in CALIB_BAND:
        torch.manual_seed(s)
        sh = feedforward_sheaf(dims)
        lims.append(2.0 / max(training_lmax(sh, X[i:i + 1]) for i in range(X.shape[0])))
    return {"limit": statistics.median(lims), "spread": max(lims) / min(lims),
            "lo": min(lims), "hi": max(lims), "n": len(lims)}


# --------------------------------------------------------------------------- records

EXTRA = ("controls_unified.jsonl.gz",)      # runs of every arc, filtered by key


class Records:
    """The runs, per arc, from `read` folders (each may hold <arc>.jsonl.gz, <arc>.jsonl
    and the files of EXTRA). With `write` set, `run` executes what is missing into
    write/<arc>.jsonl; without it, a missing record raises KeyError, so a selection can be
    replayed from the records alone."""

    def __init__(self, read=(), write=None, workers=1, quiet=False):
        self.read = [pathlib.Path(p) for p in read]
        self.write = None if write is None else pathlib.Path(write)
        self.workers, self.quiet = workers, quiet
        self._have = {}

    def have(self, arc):
        if arc not in self._have:
            have = {}
            folders = self.read + ([self.write] if self.write else [])
            for folder in folders:
                for name in (f"{arc}.jsonl.gz", f"{arc}.jsonl"):
                    have |= H.load(folder / name)
                for name in EXTRA:
                    have |= {k: r for k, r in H.load(folder / name).items()
                             if k.split("|")[1] == arc}
            self._have[arc] = have
        return self._have[arc]

    def run(self, arc, jobs, label):
        have = self.have(arc)
        missing = [j for j in jobs if key(j) not in have]
        if missing and self.write is None:
            raise KeyError(f"{len(missing)} records missing for {label}, e.g. "
                           f"{key(missing[0])}")
        if missing:
            self.write.mkdir(parents=True, exist_ok=True)
            have |= H.run(missing, label, self.workers, self.write / f"{arc}.jsonl",
                          key=key, fn=run_one)
        return have

    def log(self, *a):
        if not self.quiet:
            print(*a, flush=True)


# -------------------------------------------------------------------- shared rules

def ladder(scored):
    """The best LADDER cells of {cell: score}, best first, skipping cells scored None."""
    ok = [(s, c) for c, s in scored.items() if s is not None]
    return [c for _, c in sorted(ok, key=lambda t: (t[0], str(t[1])))][:LADDER]


def _screen(have, arc, mk, cands):
    """[(median, 0 if interior else 1, position, cell)] for the candidate cells that pass
    the screen; mk(cell, seed) is the job of a cell at a seed."""
    spec = ARCS[arc]
    passing = []
    for pos, c in enumerate(cands):
        js = [mk(c, s) for s in BANDS["screen"]]
        v, bad = H.cell(have, js, key=key, field="score", reject=collapsed)
        rough = H.median_roughness(have, js, key=key)
        _, hbad = H.cell(have, [mk(c, s) for s in HEALTH_SEEDS], key=key, field="score",
                         reject=collapsed)
        if (bad or len(v) < len(js) or hbad
                or (spec["reject_rough"] and rough is not None and rough > ROUGH_CAP)):
            continue
        interior = True
        if spec["early_stop"]:
            stops = [have[key(j)]["stop"] for j in js
                     if have.get(key(j), {}).get("stop") is not None]
            interior = bool(stops) and H.median(stops) <= 0.8 * spec["steps"]
        passing.append((H.median(v), 0 if interior else 1, pos, c))
    return passing


def _best(passing):
    inter = [p for p in passing if p[1] == 0]
    return min(inter or passing, key=lambda t: (t[1], t[0], t[2])) if passing else None


# ------------------------------------------------------------------- the control

def control(rec, arc):
    """The control of every network of `arc` (module docstring). Returns
    {arch: {"chosen", "candidates", "grid", "interior", "rounds"}}."""
    archs = ARCS[arc]["archs"]

    def bp(a, lr, s):
        return bp_job(arc, a, "adam", lr, s)

    have = rec.run(arc, [bp(a, lr, s) for a in archs for lr in CONTROL_LR
                         for s in BANDS["rank"]], f"{arc} control: rank")
    cands = {}
    for a in archs:
        sc = {}
        for lr in CONTROL_LR:
            v, bad = H.cell(have, [bp(a, lr, s) for s in BANDS["rank"]], key=key,
                            field="score", reject=collapsed)
            sc[("adam", lr)] = H.median(v) if v and not bad else None
        cands[a] = [c[1] for c in ladder(sc)]
    lrs = {a: sorted(CONTROL_LR) for a in archs}
    out = {}
    for rnd in range(1, MAX_ROUNDS + 1):
        have = rec.run(arc, [bp(a, lr, s) for a in archs for lr in cands[a]
                             for s in BANDS["rank"] + BANDS["screen"] + HEALTH_SEEDS],
                       f"{arc} control: screen round {rnd}")
        grow = False
        for a in archs:
            best = _best(_screen(have, arc, lambda lr, s: bp(a, lr, s), cands[a]))
            if best is None:
                raise RuntimeError(f"no control step for {arc} {a} passed the screen")
            lr = best[3]
            lo, hi = lrs[a][0], lrs[a][-1]
            edge = lr in (lo, hi)
            out[a] = {"chosen": ["adam", lr], "candidates": sorted(cands[a]),
                      "grid": list(lrs[a]), "interior": not edge, "rounds": rnd}
            rec.log(f"  {a} control round {rnd} -> {lr}{'  (edge: extending)' if edge else ''}")
            if edge:
                i = LR_LADDER.index(lr)
                nxt = LR_LADDER[i - 1] if lr == lo else LR_LADDER[i + 1]
                (lrs[a].insert(0, nxt) if lr == lo else lrs[a].append(nxt))
                cands[a].append(nxt)
                grow = True
        if not grow:
            break
    return out


# -------------------------------------------------------------- the joint search

def _start_axes(arc, arch):
    spec = ARCS[arc]
    fr = set(COARSE_FRAC)
    if arch in spec["grid"]:
        fr |= set(STALK_FRAC)
    return sorted(fr), sorted(MAP_ABS[spec["task"]])


def _cells(limit, fracs, maps):
    return [(round(f * limit, 8), m) for f in fracs for m in maps]


def frac_of(limit, stalk):
    """The ladder fraction a stalk step was built from (exact: rounded to 8 places)."""
    return min(FRAC_LADDER + tuple(STALK_FRAC), key=lambda f: abs(f * limit - stalk))


def _extend(axis, steps, value):
    i = steps.index(value)
    j = i + 1 if value == max(axis) else i - 1
    if not 0 <= j < len(steps):
        return None
    return sorted(set(axis) | {steps[j]})


def search(rec, arc, archs, limits):
    """The joint diffusion's (eta_A, eta) for every network in `archs` (module docstring).
    `limits` maps "arc|arch" to stability_limit's record. Returns {arch: state}."""
    task = ARCS[arc]["task"]
    rank_band, screen_band = BANDS["rank"], BANDS["screen"]
    lim = {a: limits[f"{arc}|{a}"]["limit"] for a in archs}
    state = {a: dict(zip(("fracs", "maps"), _start_axes(arc, a)), status="open",
                     rounds=0, chosen=None, median=None) for a in archs}
    for rnd in range(1, MAX_ROUNDS + 1):
        live = [a for a in archs if state[a]["status"] == "open"]
        if not live:
            break
        jobs = [job(arc, a, c[0], c[1], s) for a in live
                for c in _cells(lim[a], state[a]["fracs"], state[a]["maps"])
                for s in rank_band]
        have = rec.run(arc, jobs, f"{arc} search rank, round {rnd}")
        ladders = {}
        for a in live:
            sc = {}
            for c in _cells(lim[a], state[a]["fracs"], state[a]["maps"]):
                v, bad = H.cell(have, [job(arc, a, c[0], c[1], s) for s in rank_band],
                                key=key, field="score", reject=collapsed)
                sc[c] = H.median(v) if v and len(v) == len(rank_band) and not bad else None
            ladders[a] = ladder(sc)
        jobs = [job(arc, a, c[0], c[1], s) for a in live for c in ladders[a]
                for s in tuple(screen_band) + HEALTH_SEEDS]
        have = rec.run(arc, jobs, f"{arc} search screen, round {rnd}")
        for a in live:
            st = state[a]
            st["rounds"] = rnd
            best = _best(_screen(have, arc, lambda c, s: job(arc, a, c[0], c[1], s),
                                 ladders[a]))
            c, med = (best[3], best[0]) if best else (None, None)
            st["chosen"], st["median"] = (list(c) if c else None), med
            if c is None:
                st["status"] = "no survivor"
                continue
            f = frac_of(lim[a], c[0])
            grew = False
            for name, axis, steps, v in (("fracs", st["fracs"], FRAC_LADDER, f),
                                         ("maps", st["maps"], MAP_LADDER[task], c[1])):
                if v in (min(axis), max(axis)):
                    nxt = _extend(axis, steps, v)
                    if nxt is None:
                        st["status"] = "unsettled: ladder exhausted"
                    else:
                        st[name] = nxt
                        grew = True
            edge = [n for n, axis, v in (("stalk", st["fracs"], f), ("map", st["maps"], c[1]))
                    if v in (min(axis), max(axis))]
            if not grew and st["status"] == "open":
                st["status"] = "settled" if not edge else "unsettled"
            rec.log(f"  {a} round {rnd}: f={f:g} map={c[1]:g} -> {st['status']}")
    for a in archs:
        if state[a]["status"] == "open":
            state[a]["status"] = "unsettled: round cap"
    return state


# ------------------------------------------------------------------- the report

def report_jobs(picks):
    """{arc: [jobs]}: the joint pick and the control of every row, on the report band."""
    out = {}
    for _, rows in ROWS:
        for arc, a, _ in rows:
            m, c = joint_cell(picks, arc, a), control_cell(picks, arc, a)
            out.setdefault(arc, []).extend(
                [job(arc, a, m[0], m[1], s) for s in BANDS["report"]]
                + [bp_job(arc, a, c[0], c[1], s) for s in BANDS["report"]])
    return out


def joint_cell(picks, arc, arch):
    return picks["tune"][arc][arch]["chosen"]


def control_cell(picks, arc, arch):
    return picks["control"][arc][arch]["chosen"]


def table_rows(rec, picks):
    """One dict per row of tab:nn-beyond, from the report-band records."""
    out = []
    for group, rows in ROWS:
        for arc, a, label in rows:
            m, c = joint_cell(picks, arc, a), control_cell(picks, arc, a)
            mj = [job(arc, a, m[0], m[1], s) for s in BANDS["report"]]
            cj = [bp_job(arc, a, c[0], c[1], s) for s in BANDS["report"]]
            have = rec.run(arc, mj + cj, f"{arc} {a} report")
            vm, bm = H.cell(have, mj, key=key, field="score", reject=collapsed)
            vc, bc = H.cell(have, cj, key=key, field="score", reject=collapsed)
            pr = H.paired(have, cj, mj, key=key, field="score", reject=collapsed)
            resolved = pr["p"] < 0.05 and pr["resolved"]
            verdict = "resolved" if resolved else "CI-only" if pr["resolved"] else "unresolved"
            winner = ("joint" if pr["median"] < 0 else "backprop") if resolved else None
            out.append({"group": group, "arc": arc, "arch": a, "label": label,
                        "eta_A": m[0], "eta": m[1], "control": list(c),
                        "joint": H.median(vm), "backprop": H.median(vc),
                        "joint_bad": bm, "backprop_bad": bc, "n": pr["n"],
                        "joint_better": pr["b_better"], "p": pr["p"],
                        "median_diff": pr["median"], "ci": pr["ci"],
                        "ratio": pr["ratio_median"], "verdict": verdict,
                        "bold": (winner in (None, "joint"), winner in (None, "backprop"))})
    return out


def load_json(path):
    return json.loads(pathlib.Path(path).read_text())
