"""A feedforward ReLU network as a CPWA sheaf on a path -- one edge per layer.

An encoding restricted to LINEAR restriction maps has to split every layer in two:
a weight edge carrying [W | B] on a stalk extended with a fixed 1-block, and an
activation edge carrying diag(mask). A one-hidden-layer network becomes a 5-vertex
path.

RestrictionMap is CPWA, so ReLU(Wx + b) is itself a legal map and the bias lives
inside it. The same network is then

    x --[ ReLU(W_0 x + b_0) | id ]--> h --[ W_1 h + b_1 | id ]--> y

three vertices and two edges, with vertex_dims = layer_dims and
edge_dims = layer_dims[1:]. Depth k adds one vertex and one edge each. Each edge
still holds exactly ONE weight matrix, so every evaluation map stays affine in its
own (W, b) and the parameter side remains CPWA -- this compresses ACROSS the
activation, not across layers.

Two regimes, differing only in what is pinned:

    training    x and y both pinned, h relaxed. The two edges pull against each
                other, so the settled h is NOT ReLU(W_0 x + b_0): the label's pull
                propagates back into the hidden stalk. E > 0, and minimizing it over
                the maps IS the training objective -- though not the squared error
                itself: at one hidden layer with a scalar output the relaxed energy
                is that error divided by 1 + ||W_1||^2.
    prediction  x pinned, h and y relaxed. Every free vertex is the target of exactly
                one edge and that edge's target map is the identity, so the edges can
                be zeroed one at a time down the path: y is exactly the composed
                forward pass, the harmonic extension of the input boundary data. A
                final activation that cannot be a restriction map is priced into the
                last edge instead (ActivatedSquaredLoss), and y then settles on phi of
                the composition -- still a zero-energy global section.

At prediction the first edge's ReLU reads the PINNED input, so its cell never
switches; with one hidden layer the energy is therefore an exact quadratic in
(h, y). State-dependent switching at prediction starts at two hidden layers, where
the second edge's ReLU reads the free h_1.

    feedforward_sheaf  the sheaf of a network with given layer widths
    supervised_state   [X, hidden..., Y] -- the state these functions take
    forward            the standard forward pass, by composing the source maps
    relax              prediction as inference
    mse / bce          the losses the curves report, regression and classification
    train_curve        training by joint dynamics, loss sampled along the way
    backprop_curve     the same sheaf trained by ordinary backprop, as a control
"""

from __future__ import annotations

import time

import torch

from .dynamics import minimize
from .graph import Graph
from .infer import infer
from .joint import train_joint
from .maps import RestrictionMap
from .potentials import CrossEntropyLoss
from .sheaf import CellularSheaf


def feedforward_sheaf(layer_dims):
    """The sheaf of a feedforward ReLU network with widths `layer_dims`.

    layer_dims = [n_0, n_1, ..., n_{k+1}]: input width, hidden widths, output
    width. Vertex v holds the layer-v activations; edge e carries layer e+1's map
    ReLU(W_e x + b_e), or the affine W_e x + b_e on the last edge, whose image must
    be all of the output stalk. Every target map is the fixed identity, so an edge
    reads zero exactly when its target vertex holds what its source map produced.

    Vertices 0 and n-1 (input, output) are stubborn; the hidden ones are free.
    """
    dims = [int(d) for d in layer_dims]
    if len(dims) < 3:
        raise ValueError(f"need at least one hidden layer (3 widths), got {dims}")
    if any(d < 1 for d in dims):
        raise ValueError(f"all layer widths must be >= 1, got {dims}")

    graph = Graph.path(len(dims), stubborn=[0, len(dims) - 1])
    sheaf = CellularSheaf(graph, vertex_dim=dims, edge_dim=dims[1:])
    last = graph.n_edges - 1
    for e in range(graph.n_edges):
        sheaf.source_maps[e] = RestrictionMap(
            dims[e], dims[e + 1], activation=("linear" if e == last else "relu"))
        sheaf.target_maps[e] = RestrictionMap(dims[e + 1], dims[e + 1], identity=True)
    return sheaf


def hidden_vertices(sheaf):
    """The free (hidden-layer) vertex indices, 1 .. n-2."""
    return list(sheaf.graph.free_vertices)


def supervised_state(sheaf, X, Y=None, hidden=None):
    """The vertex list [X, <hidden>, Y] -- the state layout these functions take.

    X is (M, n_0) and Y is (M, n_{k+1}); either may carry extra leading batch axes
    as long as both agree. `hidden` supplies the hidden-layer values (one tensor
    per free vertex); the default is zeros, which is a starting point for infer and
    an ignored placeholder for train_joint. Y defaults to zeros too, for prediction
    where there is no label.
    """
    dims = sheaf.vertex_dims
    batch = X.shape[:-1]
    zeros = lambda d: torch.zeros(*batch, d, dtype=X.dtype, device=X.device)
    hidden = [zeros(dims[v]) for v in hidden_vertices(sheaf)] if hidden is None else list(hidden)
    return [X] + hidden + [zeros(dims[-1]) if Y is None else Y]


def forward(sheaf, X):
    """The standard forward pass: compose the source maps along the path.

    Because every target map is the identity, this is the unique zero-energy extension
    of X under the SQUARED cost -- what `relax` converges to by default. A network
    ending in an activation prices its last edge differently (see relax), and then the
    relaxation settles on phi of this rather than on this.
    """
    h = X
    for e in range(sheaf.graph.n_edges):
        h = sheaf.source_maps[e](h)
    return h


def relax(sheaf, X, *, optimizer="momentum", step=None, steps=20000,
          tol=1e-16, cost=None, record=False, **hparams):
    """Prediction as inference: pin X at vertex 0, relax everything downstream.

    `step` is an absolute learning rate; None leaves it to `infer`, so this holds no
    step-size policy of its own. tol stops as soon as the energy stops moving, so the
    step budget is an upper bound rather than a cost.

    `cost` prices the edges, defaulting to squared everywhere. It is what decides WHAT
    the output vertex settles on: under the default the relaxed output equals `forward`,
    the composed maps. Put an ActivatedSquaredLoss on the last edge and it settles on
    phi(forward) instead -- the network's output through a final activation that could
    not be a restriction map. The two differ, so a caller checking the relaxation
    against `forward` has to apply the same phi.

    The default is momentum rather than gradient descent because of how the
    relaxation is conditioned: at one hidden layer with a scalar output the Hessian's
    non-trivial block has determinant 1, so its eigenvalues are reciprocal and the
    condition number is lambda_max^2, which training inflates along with ||W||. Where
    that reaches ~10^4, gd at a stable step is still far from the minimum after 20k
    steps while momentum reaches machine zero. `forward` computes the same answer
    directly -- use that for bulk evaluation and this where the point is that
    relaxation and composition agree.
    """
    n = sheaf.graph.n_vertices
    rate = {} if step is None else {"lr": step}
    return infer(sheaf, supervised_state(sheaf, X), free=range(1, n),
                 optimizer=optimizer, steps=steps, tol=tol, cost=cost, record=record,
                 **rate, **hparams)


def joint_rates(M, *, alpha=1.0, beta=None, dt=0.005):
    """(hidden_lr, map_lr) for train_joint, from the (alpha, beta, dt) parameterization.

    The classical joint dynamics step the state at rate alpha and the weights at
    rate beta under one step size dt, per sample for the state and summed over the
    batch for the weights:

        omega <- omega - alpha dt  dE_m/domega_m
        theta <- theta - beta  dt  sum_m dE_m/dtheta

    train_joint descends the MEAN pattern energy, which divides both gradients by
    M, so the equivalent learning rates carry M back:

        hidden_lr = M alpha dt        map_lr = M beta dt

    beta defaults to 1/M, the standard batch normalization, which makes
    map_lr = dt. Use with inner_steps=1 and optimizer "gd"; note train_joint takes
    the map step at the freshly relaxed codes rather than simultaneously, an O(dt^2)
    difference from the simultaneous form.
    """
    beta = 1.0 / M if beta is None else beta
    return M * alpha * dt, M * beta * dt


def mse(pred, target):
    """Mean squared error over every element -- the reported regression loss."""
    return ((pred - target) ** 2).mean()


_SIGMOID_CE = CrossEntropyLoss("sigmoid")


def bce(logits, target):
    """Binary cross-entropy against 0/1 targets -- the reported classification loss.

    The output edge's own cost read off the prediction: summed over the stalk axis,
    then averaged over patterns. `logits` are what `forward` returns; the sigmoid is
    inside the cost, never in a restriction map.
    """
    return _SIGMOID_CE.energy(logits, target).mean()


def train_curve(dims, steps, data, *, optimizer="gd", hidden_optimizer=None,
                map_optimizer=None, hidden_lr=None, map_lr=None, hparams=None,
                hidden_hparams=None, map_hparams=None, dt=0.005, every=None, seed=42,
                cost=None, weight_decay=0.0, loss=None, val=None, inner_steps=1,
                update="sequential", before_map_step=None):
    """Train one sheaf by joint dynamics, sampling the loss along the way.

    `optimizer` and `hparams` name the flow on BOTH timescales, and
    hidden_optimizer / map_optimizer (with hidden_hparams / map_hparams) override
    either side. The two timescales are different problems -- the stalks have to
    RELAX between map steps, which an adaptive step that does not shrink cannot do
    -- so the useful pairing is gd on the stalks and anything on the maps. The
    per-side hparams are what make that expressible: make_optimizer rejects a name
    the chosen optimizer does not take, so gd cannot be handed `momentum=0.9`.

    hidden_lr/map_lr default to the (alpha, beta, dt) correspondence of
    joint_rates, which is exact only for "gd" (see its docstring).

    `loss` is what the recorded curves REPORT, defaulting to mse as in backprop_curve.
    It is not the objective -- that is the sheaf energy under `cost` -- so the two have
    to be chosen together: a run with a cross-entropy `cost` left on the mse default
    records a curve that RISES while the run goes well, because the logits grow away
    from {0, 1}. Pass `loss=bce` there.

    `val` is an optional (X, Y) third split, recorded as hist["val"] at the same sampled
    steps. It is what makes honest early stopping possible without checkpointing: stop at
    argmin(hist["val"]) and read hist["test"] there, so the reported number is never a
    minimum over the split it is reported on.

    `inner_steps` is how many stalk steps run per map step. The default 1 makes the two
    timescales differ by the SIZE of the stalk step alone; raising it is the other form,
    where the stalks are relaxed further between map moves. The two are not
    interchangeable, and k inner steps cost k+1 backward passes per outer step, so equal
    `steps` is not equal compute.

    `weight_decay` reaches train_joint's map_weight_decay -- the mu/2 ||delta||_F^2
    term of the regularized training energy, which bounds the parameter flow.
    `update` and `before_map_step` are passed to train_joint unchanged.

    The train/test curves come from train_joint's `record` hook, so they are
    sampled INSIDE one run. Splitting the run into pieces and measuring between
    them would rebuild the optimizers at every boundary and discard momentum and
    second-moment estimates -- fine for plain gd, and for anything else a
    different trajectory from the one being reported.

    `every` subsamples the record to keep the curves small; None picks ~400 points.
    """
    Xa, Ya, Xb, Yb = data
    loss = mse if loss is None else loss
    torch.manual_seed(seed)
    sh = feedforward_sheaf(dims)
    state = supervised_state(sh, Xa, Ya)
    h_default, m_default = joint_rates(Xa.shape[0], dt=dt)
    hidden_lr = h_default if hidden_lr is None else hidden_lr
    map_lr = m_default if map_lr is None else map_lr
    hidden_optimizer = optimizer if hidden_optimizer is None else hidden_optimizer
    map_optimizer = optimizer if map_optimizer is None else map_optimizer
    hidden_hparams = hparams if hidden_hparams is None else hidden_hparams
    map_hparams = hparams if map_hparams is None else map_hparams
    every = max(1, steps // 400) if every is None else every

    seen = [-1]                                    # step counter for the record hook

    def sample():
        seen[0] += 1
        if seen[0] % every and seen[0] != steps:
            return None
        with torch.no_grad():
            row = (seen[0], loss(forward(sh, Xa), Ya).item(),
                   loss(forward(sh, Xb), Yb).item(),
                   sh.source_maps[-1].layers[0].weight.norm().item())
            return row if val is None else row + (loss(forward(sh, val[0]), val[1]).item(),)

    t0 = time.perf_counter()
    res = train_joint(sh, state, inner_steps=inner_steps, outer_steps=steps,
                      hidden_optimizer=hidden_optimizer, hidden_lr=hidden_lr,
                      hidden_hparams=dict(hidden_hparams or {}),
                      map_optimizer=map_optimizer, map_lr=map_lr,
                      map_hparams=dict(map_hparams or {}),
                      map_weight_decay=weight_decay, cost=cost, record=sample,
                      update=update, before_map_step=before_map_step)
    kept = [s for s in res.trajectory if s is not None]
    hist = {"step": [s[0] for s in kept], "train": [s[1] for s in kept],
            "test": [s[2] for s in kept], "wnorm": [s[3] for s in kept],
            "energy": res.energies[1:].tolist(),
            "seconds": time.perf_counter() - t0, "codes": res.codes}
    if val is not None:
        hist["val"] = [s[4] for s in kept]
    return sh, hist


def backprop_curve(dims, steps, data, *, optimizer="adam", lr=1e-2, every=None,
                   seed=42, loss=None, val=None):
    """The controlled baseline: the SAME sheaf, trained by ordinary backprop.

    Descends the forward-pass loss over the restriction-map parameters directly,
    with no hidden stalk in the picture -- same architecture, same initialization,
    same parameters as train_curve, only the training rule differs. Same return as
    train_curve, (sheaf, hist) with "step"/"train"/"test"/"seconds", so the
    baseline can be drawn as a curve beside the joint-dynamics runs instead of only
    as a final number. Same seed means the same initial sheaf, which is what makes
    the two comparable.
    """
    Xa, Ya, Xb, Yb = data
    loss = mse if loss is None else loss
    torch.manual_seed(seed)
    sh = feedforward_sheaf(dims)
    variables = [p for p in sh.parameters() if p.requires_grad]
    every = max(1, steps // 400) if every is None else every

    seen, kept = [-1], []

    def sample():
        seen[0] += 1
        if seen[0] % every and seen[0] != steps:
            return None
        with torch.no_grad():
            row = (seen[0], loss(forward(sh, Xa), Ya).item(),
                   loss(forward(sh, Xb), Yb).item())
            kept.append(row if val is None
                        else row + (loss(forward(sh, val[0]), val[1]).item(),))
        return None

    t0 = time.perf_counter()
    minimize(variables, lambda: loss(forward(sh, Xa), Ya), optimizer=optimizer, lr=lr,
             steps=steps, record=sample)
    hist = {"step": [s[0] for s in kept], "train": [s[1] for s in kept],
            "test": [s[2] for s in kept], "seconds": time.perf_counter() - t0}
    if val is not None:
        hist["val"] = [s[3] for s in kept]
    return sh, hist
