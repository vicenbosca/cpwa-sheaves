"""The selection protocol of Appendix D, declared once for both tasks.

tab:nn-hyper lists ten step sizes per task (four sheaf methods and the backpropagation
control, at two depths). This module is where they come from -- the grids they were
searched over, the seeds they were searched on, the rules a candidate had to survive, and
the values the paper uses.

WHY THE PROTOCOL LOOKS LIKE THIS. Ranking grid cells by loss at a fixed step budget picks
points ON the stability boundary: a larger step converges faster, so the best loss sits at
the largest rates that happened to survive the seeds you drew. And five seeds cannot
certify stability -- at a 20% failure rate, P(no failure in 5) = 0.8^5 = 33%. So selection
runs in three stages on three DISJOINT seed bands:

    rank    5 seeds     shortlist a ladder of candidate cells (the whole grid on the first
                        seed, then the best LADDER cells on all five)
    screen  30 seeds    reject the unstable ones, then rank the survivors; the pick must
                        also be healthy on seeds 42-44, the seeds of the single-run figures
    report  30 seeds    held out from both; this is what the paper reports

TWO REFINEMENTS THAT EACH COST REAL LOSS TO LEARN.

  * The screen ranks its SURVIVORS on its own 30 seeds instead of taking the first cell
    that merely passes in rank order. Five seeds misrank: one arm's first passing cell was
    rougher and higher-loss than a cell further down the same ladder, which was better on
    the screen band AND on the held-out band. Ranking here spends nothing -- 30 seeds is
    six times the evidence and is still not the reporting band.

  * A cell is rejected for roughness on the MEDIAN of the band, not on every run. Zero
    tolerance across 30 seeds rejects cells that are clean on 28 or 29 of them, and
    measured that way it cost 1.16-1.17x of loss for nothing. Collapse is different:
    catastrophic and binary, so it is rejected per run with zero tolerance.

Torch-free, so a summary can be re-derived from a JSONL without it. `absolute_rates`
duplicates `sheaf.network.joint_rates`' arithmetic for that reason; the test suite gates
the two against each other.
"""

from __future__ import annotations

METHODS = ("gd", "momentum", "rmsprop", "adam")
CONTROL = "backprop"
ARMS = METHODS + (CONTROL,)

# The seed the paper itself draws, and the small set a chosen cell must be healthy on.
# A CONSTRAINT, applied after the ranking, never part of it: ranking on these would tune
# the choice to flatter one figure. It exists because a cell can screen cleanly on thirty
# seeds and still collapse on the one the published figure is drawn from.
FIGURE_SEED = 42
HEALTH_SEEDS = (42, 43, 44)

# Shape hyperparameters for the map flow, held fixed across the sweep so what varies is
# the step size. `gd` takes none.
MAP_HPARAMS = {"gd": {}, "momentum": {"momentum": 0.9}, "rmsprop": {"alpha": 0.9},
               "adam": {"betas": (0.9, 0.99)}}

# The control is ordinary backpropagation with adam. Its optimizer axis is deliberately
# closed: the paper labels the baseline "backprop with adam", and opening the axis
# would change what the figure is called rather than what it measures. Only the rate is
# swept, on the same bands and the same criterion as the four methods.
CONTROL_OPT = "adam"
CONTROL_LR = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

# Both axes as multiples of the rates `joint_rates` gives, so one number means the same
# relative aggressiveness at either depth. The stalk range differs by depth only because
# the deeper net's base rate is larger; x300 exists at one hidden layer because the
# shipped cell sits at x100 and an edge winner would mean the grid was too narrow.
STALK_MULT = {"1H": (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
              "2H": (1.0, 3.0, 10.0, 30.0, 100.0)}
MAP_MULT = {
    "gd":       (10.0, 30.0, 100.0, 300.0, 1000.0),
    "momentum": (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    "rmsprop":  (0.015, 0.05, 0.2, 0.6, 2.0, 6.0, 20.0),
    "adam":     (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0),
}

LADDER = 6              # candidates carried from rank into the screen
ROUGH_CAP = 1.5         # decades of upward movement a training curve may total
COLLAPSED_ACC = 0.90    # below this at the chosen stop, the run never learned the task
DIVERGED = 1e3          # a loss this large is not slow, it is gone


# --------------------------------------------------------------------------- the arcs

# `every` is how often a run records its loss. For regression the criterion is the value
# at the budget, so `every` cannot move it and is chosen for figure and roughness
# resolution; for classification the stop is located to the nearest record, so `every` is
# part of the measurement and matches what the paper runs.
ARCS = {
    "regression": {
        "sections": "D.1-D.3, regression",
        "archs": {"1H": ([2, 30, 1], 0.005), "2H": ([2, 10, 8, 1], 0.01)},
        "steps": 20000,
        "every": 100,
        "criterion": "final test MSE at 20000 steps",
        "label": "MSE",
        "bands": {"rank": tuple(range(100, 105)),
                  "screen": tuple(range(400, 430)),
                  "report": tuple(range(200, 230))},
        # Collapse rejects here as it does on the other arc. It changes no pick -- every
        # regression cell holding collapsed runs is orders of magnitude off the pace, since
        # a fixed-budget endpoint criterion already ranks a network that never learned dead
        # last. What it changes is the SCREEN TABLE, where such a cell otherwise reads
        # "PASS" beside a hopeless median instead of the failure it is.
        #
        # Roughness is the one rule that does not carry over, and it is measured and
        # printed rather than enforced. A cap earns its keep where the criterion reads a
        # SINGLE POINT on the curve and so cannot tell a smooth descent from a spiky one
        # passing through the same place. A fixed-budget endpoint can: measured over the
        # last fifth of the budget, the reported value sits within 4-8% of its local median
        # for every arm here, and the smoothest arm is no better on that score than the
        # roughest. Enforcing 1.5 would reject 6 of 10 cells to fix nothing.
        "reject_rough": False,
        "reject_collapse": True,
        # No third split exists: the regression data is train/test only, so the criterion
        # is read on the split it is reported on. Across SEEDS it is still held out -- the
        # rate was chosen on other seeds -- but it is a floor rather than an early-stopped
        # number, and no early stop is taken.
        "early_stop": False,
    },
    "classification": {
        "sections": "D.1-D.3, classification",
        "archs": {"1H": ([2, 25, 1], 0.005), "2H": ([2, 10, 8, 1], 0.01)},
        "steps": 3000,
        "every": 25,
        "criterion": "test cross-entropy at the validation minimum",
        "label": "cross-entropy",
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
    """(stalk rate per pattern, map learning rate) for one grid cell.

    `joint_rates(M, dt)` returns `(M*dt, dt)`, and a run is given `hidden_lr = M * stalk`
    because the joint dynamics descend the MEAN pattern energy, which divides a pattern's
    own gradient by M. So the per-pattern coefficient is `dt * hidden_mult` and M cancels.
    """
    return dt * hidden_mult, dt * map_mult


# ----------------------------------------------------------- what the paper uses

# The operating points the paper runs, as (hidden_mult, map_mult) -- the form the grid
# searches in. The summary prints these beside whatever this protocol selects and flags
# any disagreement; it never overwrites them.
SHIPPED = {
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

# The recorded runs at seed 42 (the seed of the single-run figures), to four decimals. The
# gate stage reproduces these before any grid runs: a harness that cannot land them is not
# running the experiment the records come from, and every later number would be about a
# different one.
#
# regression:     (final train MSE, final test MSE)
# classification: (test CE at the stop, accuracy at the stop, the stop, test CE at the end)
SEED42 = {
    "regression": {
        "1H": {"gd": (0.0084, 0.0116), "momentum": (0.0109, 0.0143),
               "rmsprop": (0.0019, 0.0041), "adam": (0.0012, 0.0024),
               CONTROL: (0.0009, 0.0032)},
        "2H": {"gd": (0.0080, 0.0115), "momentum": (0.0151, 0.0193),
               "rmsprop": (0.0058, 0.0111), "adam": (0.0042, 0.0054),
               CONTROL: (0.0028, 0.0063)},
    },
    "classification": {
        "1H": {"gd": (0.0733, 0.978, 1925, 0.0760),
               "momentum": (0.0688, 0.976, 2075, 0.0710),
               "rmsprop": (0.0647, 0.972, 1625, 0.0785),
               "adam": (0.0601, 0.978, 2025, 0.0689),
               CONTROL: (0.0686, 0.976, 1675, 0.0840)},
        "2H": {"gd": (0.0647, 0.972, 2025, 0.0657),
               "momentum": (0.0722, 0.970, 3000, 0.0722),
               "rmsprop": (0.0816, 0.966, 600, 0.1827),
               "adam": (0.0615, 0.972, 1350, 0.1013),
               CONTROL: (0.0586, 0.976, 425, 0.0888)},
    },
}


# ------------------------------------------------------------------- the pick rules

def cells(arc, arch, method):
    """Every (hidden_mult, map_mult) in the grid for one arm, or every lr for the control."""
    if method == CONTROL:
        return [(lr,) for lr in CONTROL_LR]
    return [(hm, mm) for hm in STALK_MULT[arch] for mm in MAP_MULT[method]]


def shipped_cell(arc, arch, arm):
    """The cell the paper ships, in the tuple form a job takes."""
    s = SHIPPED[arc][arch][arm]
    return (s,) if arm == CONTROL else tuple(s)


def ladder(scored, keep=LADDER):
    """Best-first candidates from {cell: score}, dropping cells that failed anywhere.

    A cell that blew up on a ranking seed is not a candidate whatever its median: the
    surviving runs are a biased sample of the ones that did not.
    """
    return [c for _, c in sorted((s, c) for c, s in scored.items() if s is not None)][:keep]


def pick(passing):
    """The chosen cell from [(screen median, ladder position, cell, interior)].

    Best screen median wins, ladder position breaking ties. Cells whose stop is interior
    win outright where any exist: a validation minimum at the budget is censored, so its
    loss is where the run was cut off. Where nothing turns around -- and at two hidden
    layers `gd` and `momentum` genuinely do not overfit -- the best censored cell stands.
    """
    interior = [c for c in passing if c[3]]
    return min(interior or passing) if passing else None
