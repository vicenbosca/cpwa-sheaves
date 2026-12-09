"""The selection protocol of Appendix D.1-D.3 for both tasks: grids, seed bands, the rules a
cell must pass, and the cells the paper reports (`PAPER`).

Each arm (joint diffusion with one of four map optimizers, and the backpropagation control)
is selected per task and depth on its own grid, in three stages on disjoint seed bands:

    rank    5 seeds   every cell on the first seed, then the best LADDER on all five,
                      re-ordered by median score
    screen  30 seeds  a cell fails on any unusable run, and on classification on a median
                      training roughness above ROUGH_CAP; the passing cells are ranked by
                      median score, ladder position breaking ties, and on classification a
                      cell whose median stop lies within the first 80% of the budget wins
                      over one whose does not. The pick is the best passing cell with no
                      unusable run on HEALTH_SEEDS.
    report  30 seeds  held out: the pick, and the paper's cell where the two differ

A run is unusable when it fails (a non-finite loss, or one above DIVERGED) or collapses
(`arcs.collapsed`). In the rank stage a cell is dropped on any unusable run, and on
classification also when its first-seed training curve is rougher than ROUGH_CAP.

A cell is (stalk multiple, map multiple) of the depth's base step dt, or the control's
learning rate; `absolute_rates` turns a cell into step sizes.
"""

from __future__ import annotations

METHODS = ("gd", "momentum", "rmsprop", "adam")
CONTROL = "backprop"
ARMS = METHODS + (CONTROL,)
NAME = {"gd": "Gradient descent", "momentum": "Momentum", "rmsprop": "RMSProp",
        "adam": "Adam", "backprop": "Backpropagation"}

FIGURE_SEED = 42                # the seed of the single-run figures
HEALTH_SEEDS = (42, 43, 44)     # a pick must have no unusable run on these

# Fixed shape hyperparameters of the map optimizers; only the step sizes are searched.
MAP_HPARAMS = {"gd": {}, "momentum": {"momentum": 0.9}, "rmsprop": {"alpha": 0.9},
               "adam": {"betas": (0.9, 0.99)}}

# The control: backpropagation with Adam, its learning rate searched on CONTROL_LR.
CONTROL_OPT = "adam"
CONTROL_LR = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

# The grid axes, as multiples of the depth's base step dt.
STALK_MULT = {"1H": (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
              "2H": (1.0, 3.0, 10.0, 30.0, 100.0)}
MAP_MULT = {
    "gd":       (10.0, 30.0, 100.0, 300.0, 1000.0),
    "momentum": (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    "rmsprop":  (0.015, 0.05, 0.2, 0.6, 2.0, 6.0, 20.0),
    "adam":     (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0),
}

LADDER = 6              # cells carried from rank into the screen
ROUGH_CAP = 1.5         # decades a training curve may rise in total
COLLAPSED_ACC = 0.90    # classification: a lower accuracy at the stop is a collapsed run
DIVERGED = 1e3          # a recorded loss above this is a diverged run

# Per task: networks and base steps, budget, recording interval (on classification the stop
# is located to the nearest record), criterion, seed bands, and which rules apply.
ARCS = {
    "regression": {
        "archs": {"1H": ([2, 30, 1], 0.005), "2H": ([2, 10, 8, 1], 0.01)},
        "steps": 20000,
        "every": 100,
        "criterion": "final test MSE at 20000 steps",
        "bands": {"rank": tuple(range(100, 105)),
                  "screen": tuple(range(400, 430)),
                  "report": tuple(range(200, 230))},
        "reject_rough": False,      # roughness is printed, not enforced
        "reject_collapse": True,
        "early_stop": False,        # no validation split: the score is the final test MSE
    },
    "classification": {
        "archs": {"1H": ([2, 25, 1], 0.005), "2H": ([2, 10, 8, 1], 0.01)},
        "steps": 3000,
        "every": 25,
        "criterion": "test cross-entropy at the validation minimum",
        "bands": {"rank": tuple(range(3000, 3005)),
                  "screen": tuple(range(3100, 3130)),
                  "report": tuple(range(3200, 3230))},
        "reject_rough": True,
        "reject_collapse": True,
        "early_stop": True,
    },
}

ARCHS = ("1H", "2H")


def absolute_rates(dt, hidden_mult, map_mult):
    """(stalk step per pattern, map learning rate) of a grid cell."""
    return dt * hidden_mult, dt * map_mult


# The cells of tab:nn-hyper (the screen's picks): (stalk multiple, map multiple) per method,
# the learning rate for the control.
PAPER = {
    "regression": {
        "1H": {"gd": (30.0, 100.0), "momentum": (30.0, 3.0),
               "rmsprop": (100.0, 0.05), "adam": (100.0, 0.2), CONTROL: 0.1},
        "2H": {"gd": (30.0, 30.0), "momentum": (30.0, 1.0),
               "rmsprop": (30.0, 0.2), "adam": (30.0, 0.06), CONTROL: 0.03},
    },
    "classification": {
        "1H": {"gd": (100.0, 300.0), "momentum": (100.0, 30.0),
               "rmsprop": (100.0, 0.2), "adam": (100.0, 0.2), CONTROL: 0.003},
        "2H": {"gd": (30.0, 100.0), "momentum": (30.0, 10.0),
               "rmsprop": (30.0, 0.2), "adam": (30.0, 0.2), CONTROL: 0.003},
    },
}


def cells(arch, arm):
    """The grid of one arm: every (stalk multiple, map multiple), or every (lr,)."""
    if arm == CONTROL:
        return [(lr,) for lr in CONTROL_LR]
    return [(hm, mm) for hm in STALK_MULT[arch] for mm in MAP_MULT[arm]]


def paper_cell(arc, arch, arm):
    """The paper's cell of one arm, as a tuple like those of `cells`."""
    s = PAPER[arc][arch][arm]
    return (s,) if arm == CONTROL else tuple(s)


def ladder(scored):
    """The best LADDER cells of {cell: score}, best first, skipping cells scored None."""
    return [c for _, c in sorted((s, c) for c, s in scored.items() if s is not None)][:LADDER]


def pick(passing):
    """The best of [(screen median, ladder position, cell, interior stop)]: an interior
    cell if any, then the lowest median, then the earliest position. None if empty."""
    interior = [c for c in passing if c[3]]
    return min(interior or passing) if passing else None
