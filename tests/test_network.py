"""Tests for sheaf.network: a feedforward ReLU network as a CPWA sheaf on a path."""

import math

import pytest
import torch

from sheaf.infer import infer
from sheaf.network import (backprop_curve, bce, feedforward_sheaf, forward,
                           hidden_vertices, joint_rates, mse, relax, supervised_state,
                           train_curve)
from sheaf.maps import RestrictionMap
from sheaf.potentials import ActivatedSquaredLoss, CrossEntropyLoss

F64 = torch.float64

ONE_H = [3, 5, 1]
TWO_H = [3, 5, 4, 1]


def _data(n_in=3, n_out=1, n_train=8, n_test=4, seed=0):
    """(X_train, Y_train, X_test, Y_test) in the batch-leading layout."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n_train, n_in, generator=g, dtype=F64),
            torch.randn(n_train, n_out, generator=g, dtype=F64),
            torch.randn(n_test, n_in, generator=g, dtype=F64),
            torch.randn(n_test, n_out, generator=g, dtype=F64))


def _relaxation_hessian(sheaf, X):
    """Autograd Hessian of E in the free coordinates (h..., y), with X pinned.

    Built from the energy itself rather than by hand, so it is an independent
    witness for the predicted spectrum. One unbatched input.
    """
    dims = list(sheaf.vertex_dims)
    free = dims[1:]
    splits = torch.tensor(free).cumsum(0)[:-1].tolist()

    def energy(flat):
        parts = torch.tensor_split(flat, splits)
        state = [X] + [p.reshape(1, d) for p, d in zip(parts, free)]
        return sheaf.energy(state).squeeze()

    return torch.autograd.functional.hessian(energy, torch.zeros(sum(free), dtype=F64))


# --------------------------------------------------------------------------
# the construction
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dims", [ONE_H, TWO_H, [1, 1, 1], [2, 30, 1]])
def test_one_vertex_per_layer_one_edge_per_map(dims):
    """The whole point of the CPWA encoding: vertices = layers, edges = maps.

    An encoding restricted to linear maps has to split every layer into a weight
    edge and an activation edge, so it needs 2k+1 vertices and 2k edges for k maps.
    """
    sh = feedforward_sheaf(dims)
    n_maps = len(dims) - 1
    assert sh.graph.n_vertices == len(dims)
    assert sh.graph.n_edges == n_maps
    assert list(sh.vertex_dims) == dims
    assert list(sh.edge_dims) == dims[1:]
    # no extended stalks: nothing is widened by a 1-block
    assert sum(sh.vertex_dims) == sum(dims)
    # the compression, stated against what the split encoding would need
    assert (sh.graph.n_vertices, sh.graph.n_edges) < (2 * n_maps + 1, 2 * n_maps)


def test_path_edges_run_input_to_output():
    """Edge e joins layer e to layer e+1, oriented forwards."""
    sh = feedforward_sheaf(TWO_H)
    assert list(sh.graph.edges) == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("dims", [ONE_H, TWO_H, [2, 7, 6, 5, 3]])
def test_boundary_is_stubborn_and_hidden_is_free(dims):
    """x and y are the data; every hidden layer is a free vertex."""
    sh = feedforward_sheaf(dims)
    assert set(sh.graph.stubborn_vertices) == {0, len(dims) - 1}
    assert hidden_vertices(sh) == list(range(1, len(dims) - 1))


@pytest.mark.parametrize("dims", [ONE_H, TWO_H])
def test_source_maps_relu_except_a_linear_output(dims):
    """The last map must reach negative values -- a regression target is not
    confined to the non-negative orthant -- so it alone is affine."""
    sh = feedforward_sheaf(dims)
    last = sh.graph.n_edges - 1
    for e in range(sh.graph.n_edges):
        m = sh.source_maps[e]
        assert m.activation == ("linear" if e == last else "relu")
        assert m.depth == 1                       # exactly one weight matrix per edge
        assert (m.in_dim, m.out_dim) == (dims[e], dims[e + 1])

    # behaviourally: the ReLU maps clamp, the output map does not
    for e in range(last):
        z = sh.source_maps[e](torch.randn(64, dims[e], dtype=F64))
        assert z.min() >= 0.0
    W = sh.source_maps[last].layers[0].weight.detach()
    far = -1e3 * W.sum(dim=0, keepdim=True)       # push along -W^T
    assert sh.source_maps[last](far).min() < 0.0


@pytest.mark.parametrize("dims", [ONE_H, TWO_H])
def test_target_maps_are_the_fixed_identity(dims):
    """An edge reads zero exactly when its target holds what its source produced,
    which is what makes `forward` the zero-energy extension. Nothing to learn."""
    sh = feedforward_sheaf(dims)
    for e in range(sh.graph.n_edges):
        m = sh.target_maps[e]
        assert m.is_identity
        assert list(m.parameters()) == []
        v = torch.randn(6, dims[e + 1], dtype=F64)
        assert torch.equal(m(v), v)


def test_trainable_parameters_are_exactly_the_layer_weights_and_biases():
    """sum_e (n_e * n_{e+1} + n_{e+1}) -- the identity targets contribute nothing."""
    dims = TWO_H
    sh = feedforward_sheaf(dims)
    expected = sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))
    assert sum(p.numel() for p in sh.parameters()) == expected
    assert all(p.requires_grad for p in sh.parameters())


@pytest.mark.parametrize("dims", [[], [4], [4, 1], [2, 2]])
def test_rejects_fewer_than_one_hidden_layer(dims):
    with pytest.raises(ValueError, match="at least one hidden layer"):
        feedforward_sheaf(dims)


@pytest.mark.parametrize("dims", [[0, 4, 1], [2, 0, 1], [2, 4, 0], [2, -1, 1]])
def test_rejects_non_positive_widths(dims):
    with pytest.raises(ValueError, match="widths must be >= 1"):
        feedforward_sheaf(dims)


# --------------------------------------------------------------------------
# forward
# --------------------------------------------------------------------------

def test_forward_is_the_hand_composed_network():
    """ReLU(W_0 x + b_0) then W_1 h + b_1, computed independently of the sheaf."""
    torch.manual_seed(0)
    sh = feedforward_sheaf(ONE_H)
    W0, b0 = (p.detach() for p in (sh.source_maps[0].layers[0].weight,
                                   sh.source_maps[0].layers[0].bias))
    W1, b1 = (p.detach() for p in (sh.source_maps[1].layers[0].weight,
                                   sh.source_maps[1].layers[0].bias))
    X = torch.randn(7, ONE_H[0], dtype=F64)
    want = torch.relu(X @ W0.T + b0) @ W1.T + b1
    assert torch.allclose(forward(sh, X), want, atol=0, rtol=0)


def test_forward_preserves_leading_batch_axes():
    torch.manual_seed(0)
    sh = feedforward_sheaf(ONE_H)
    X = torch.randn(2, 5, ONE_H[0], dtype=F64)
    assert forward(sh, X).shape == (2, 5, 1)


# --------------------------------------------------------------------------
# prediction: relaxing {h, y} with x pinned reaches a global section
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dims", [ONE_H, TWO_H])
def test_relax_reaches_the_forward_pass_at_zero_energy(dims):
    """A path has no cycle, so every edge can reach zero at once: the relaxed
    state is a global section and its output vertex IS the forward pass.

    At two hidden layers the second edge's ReLU reads the free h_1, so this is a
    genuinely state-dependent relaxation, not one quadratic.
    """
    torch.manual_seed(0)
    sh = feedforward_sheaf(dims)
    X = torch.randn(6, dims[0], dtype=F64)
    r = relax(sh, X, steps=40000, tol=1e-30)
    assert float(r.energies[-1].max()) < 1e-20
    assert (r.x[-1] - forward(sh, X).detach()).abs().max() < 1e-10
    # and every intermediate vertex holds its own layer's activations
    for i, v in enumerate(hidden_vertices(sh)):
        h = X
        for e in range(v):
            h = sh.source_maps[e](h)
        assert (r.x[v] - h.detach()).abs().max() < 1e-10


def test_relax_step_is_an_absolute_learning_rate():
    """`step` goes straight through to infer's lr; omitting it leaves infer's own
    default, so relax holds no step-size policy of its own."""
    torch.manual_seed(3)
    sh = feedforward_sheaf(ONE_H)
    X = torch.randn(5, ONE_H[0], dtype=F64)

    explicit = relax(sh, X, optimizer="gd", step=0.05, steps=50, tol=None)
    direct = infer(sh, supervised_state(sh, X), free=range(1, sh.graph.n_vertices),
                   optimizer="gd", lr=0.05, steps=50, tol=None)
    for a, b in zip(explicit.x, direct.x):
        assert torch.equal(a, b)

    # and a bigger step really is a different trajectory, not a silently ignored one
    bigger = relax(sh, X, optimizer="gd", step=0.2, steps=50, tol=None)
    assert not torch.equal(bigger.x[-1], explicit.x[-1])


# --------------------------------------------------------------------------
# the conditioning of the relaxation
# --------------------------------------------------------------------------

def test_one_hidden_layer_conditioning_is_the_square_of_lambda_max():
    """The scalar-output relaxation Hessian [[I + W^T W, -W^T], [-W, I]] acts
    non-trivially only on span{W^T} x R, and that block has determinant 1. So its
    eigenvalues are reciprocal -- hence cond = lambda_max^2 -- and with
    s = ||W||^2 they are ((2 + s) +/- sqrt(s^2 + 4s)) / 2. That is why training,
    which inflates ||W||, degrades the conditioning quadratically, and why `relax`
    defaults to momentum. Checked against the autograd Hessian of the energy, on an
    untrained and a scaled-up map."""
    torch.manual_seed(1)
    sh = feedforward_sheaf(ONE_H)
    X = torch.randn(1, ONE_H[0], dtype=F64)

    for gain in (1.0, 7.0):                       # 7x stands in for a trained map
        with torch.no_grad():
            sh.source_maps[1].layers[0].weight.mul_(gain)
        s = float((sh.source_maps[1].layers[0].weight.detach() ** 2).sum())
        ev = torch.linalg.eigvalsh(_relaxation_hessian(sh, X))
        lmax, lmin = float(ev[-1]), float(ev[0])
        root = (s * s + 4.0 * s) ** 0.5
        assert lmax == pytest.approx((2.0 + s + root) / 2.0, rel=1e-12)
        assert lmin == pytest.approx((2.0 + s - root) / 2.0, rel=1e-12)
        assert lmax * lmin == pytest.approx(1.0, rel=1e-12)
        assert lmax / lmin == pytest.approx(lmax ** 2, rel=1e-12)


# --------------------------------------------------------------------------
# supervised_state
# --------------------------------------------------------------------------

def test_supervised_state_layout_and_zero_defaults():
    """[X, hidden..., Y], with zeros standing in for whatever is not supplied."""
    torch.manual_seed(0)
    sh = feedforward_sheaf(TWO_H)
    X, Y = torch.randn(4, TWO_H[0], dtype=F64), torch.randn(4, TWO_H[-1], dtype=F64)

    full = supervised_state(sh, X, Y)
    assert len(full) == sh.graph.n_vertices
    assert torch.equal(full[0], X) and torch.equal(full[-1], Y)
    assert [t.shape[-1] for t in full] == TWO_H
    for v in hidden_vertices(sh):
        assert torch.equal(full[v], torch.zeros_like(full[v]))

    no_label = supervised_state(sh, X)            # prediction: no Y to pin
    assert torch.equal(no_label[-1], torch.zeros(4, TWO_H[-1], dtype=F64))

    given = [torch.full((4, d), 3.0, dtype=F64) for d in TWO_H[1:-1]]
    warm = supervised_state(sh, X, Y, hidden=given)
    assert all(torch.equal(warm[v], g) for v, g in zip(hidden_vertices(sh), given))


def test_supervised_state_follows_the_inputs_dtype_and_batch_shape():
    """Nothing is hardcoded: the filled-in tensors adopt X's dtype, device and
    leading batch axes."""
    torch.manual_seed(0)
    sh = feedforward_sheaf(ONE_H)
    X = torch.randn(2, 3, ONE_H[0], dtype=torch.float32)
    state = supervised_state(sh, X)
    for t in state:
        assert t.shape[:-1] == (2, 3)
        assert t.dtype == X.dtype and t.device == X.device


# --------------------------------------------------------------------------
# training: x and y both pinned, the hidden stalk relaxed
# --------------------------------------------------------------------------

def test_min_hidden_energy_is_the_output_error_divided_by_the_maps_gain():
    """The exact training objective at one hidden layer with a scalar output:

        min_h E = (1/2) ||y - f(x)||^2 / (1 + ||W_1||^2)

    Pinning y makes the energy an exact quadratic in h (edge 0's ReLU reads the
    pinned x, so its cell cannot switch), and eliminating h by Sherman-Morrison
    leaves the squared error scaled down by the output map's gain. So training
    descends the error DIVIDED by that gain, not the error.
    """
    torch.manual_seed(1)
    sh = feedforward_sheaf([3, 6, 1])
    X, Y = torch.randn(5, 3, dtype=F64), torch.randn(5, 1, dtype=F64)
    s = float((sh.source_maps[1].layers[0].weight.detach() ** 2).sum())

    r = infer(sh, supervised_state(sh, X, Y), free=[1], optimizer="momentum",
              lr=0.05, momentum=0.9, steps=200000, tol=1e-30)
    residual = Y - forward(sh, X).detach()
    want = 0.5 * (residual ** 2).sum(dim=-1) / (1.0 + s)
    assert torch.allclose(sh.energy(r.x).detach(), want, atol=1e-12, rtol=1e-10)


def test_pinning_the_label_pulls_the_hidden_stalk_off_the_forward_activation():
    """The two regimes differ in more than bookkeeping: with y pinned to a label
    the two edges pull against each other, so the settled h is NOT
    ReLU(W_0 x + b_0) and the energy does not reach zero."""
    torch.manual_seed(1)
    sh = feedforward_sheaf(ONE_H)
    X, Y = torch.randn(5, ONE_H[0], dtype=F64), torch.randn(5, 1, dtype=F64)

    trained = infer(sh, supervised_state(sh, X, Y), free=[1], optimizer="momentum",
                    lr=0.05, momentum=0.9, steps=20000, tol=1e-30)
    activation = sh.source_maps[0](X).detach()
    assert (trained.x[1] - activation).abs().max() > 1e-3
    assert float(sh.energy(trained.x).detach().min()) > 1e-6

    # the same sheaf and input, y free instead of pinned: back to zero
    predicted = relax(sh, X, steps=40000, tol=1e-30)
    assert (predicted.x[1] - activation).abs().max() < 1e-10


# --------------------------------------------------------------------------
# joint_rates / mse
# --------------------------------------------------------------------------

def test_joint_rates_carry_the_batch_size_back():
    """train_joint descends the MEAN pattern energy, dividing both gradients by M,
    so the equivalent rates multiply it back."""
    M, alpha, beta, dt = 12, 2.0, 0.25, 0.01
    assert joint_rates(M, alpha=alpha, beta=beta, dt=dt) == (M * alpha * dt, M * beta * dt)


def test_joint_rates_default_beta_is_batch_normalization():
    """beta = 1/M is the standard batch mean, which makes map_lr exactly dt."""
    for M in (1, 7, 300):
        hidden_lr, map_lr = joint_rates(M, dt=0.005)
        assert map_lr == pytest.approx(0.005)
        assert hidden_lr == pytest.approx(M * 0.005)


def test_mse_averages_over_every_element():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=F64)
    b = torch.tensor([[1.0, 0.0], [0.0, 4.0]], dtype=F64)
    assert mse(a, b) == pytest.approx((0 + 4 + 9 + 0) / 4)


def test_bce_is_binary_cross_entropy_with_logits():
    """It reads logits, not probabilities -- the sigmoid lives inside the cost."""
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 1, generator=g, dtype=F64)
    Y = (torch.rand(6, 1, generator=g, dtype=F64) > 0.5).to(F64)
    want = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y)
    assert bce(logits, Y).item() == pytest.approx(want.item())


def test_bce_sums_the_stalk_axis_and_averages_the_patterns():
    """The convention every EdgeLoss uses: (..., k) -> (...), then mean over patterns.
    On a multi-coordinate output that is a SUM over coordinates, not a mean."""
    logits = torch.zeros(4, 3, dtype=F64)
    Y = torch.zeros(4, 3, dtype=F64)
    assert bce(logits, Y).item() == pytest.approx(3 * math.log(2))


# --------------------------------------------------------------------------
# train_curve
# --------------------------------------------------------------------------

def test_train_curve_reduces_the_loss_and_reports_a_history():
    data = _data()
    sh, hist = train_curve(ONE_H, 400, data, optimizer="gd", hidden_lr=4.0,
                           map_lr=0.05, seed=0)
    assert set(hist) == {"step", "train", "test", "wnorm", "energy", "seconds", "codes"}
    assert hist["train"][-1] < hist["train"][0]
    assert hist["step"][0] == 0 and hist["step"][-1] == 400
    assert len(hist["energy"]) == 400
    # the recorded curve is the sheaf that came back, not a copy left behind
    assert mse(forward(sh, data[0]), data[1]).item() == pytest.approx(hist["train"][-1])


def test_train_curve_records_the_output_maps_gain_and_the_settled_codes():
    """`wnorm` tracks ||W_last||, the quantity the reduced-energy identity divides by,
    so a run that lowers its loss by inflating the gain instead of fitting is visible
    in the history. The record fires for the initial state and then after each step,
    so wnorm[0] is the initialization and wnorm[-1] is the returned sheaf. `codes` is
    the settled hidden state, one (M, d_v) tensor per free vertex."""
    data = _data(n_in=2, n_train=8)
    dims = [2, 4, 1]
    sh, hist = train_curve(dims, 20, data, optimizer="gd", hidden_lr=4.0, map_lr=0.05,
                           every=1, seed=3)
    torch.manual_seed(3)
    at_init = feedforward_sheaf(dims).source_maps[-1].layers[0].weight.detach().norm()

    assert hist["wnorm"][0] == pytest.approx(float(at_init), rel=1e-15)
    assert hist["wnorm"][-1] == pytest.approx(
        float(sh.source_maps[-1].layers[0].weight.detach().norm()), rel=1e-15)
    assert [tuple(c.shape) for c in hist["codes"]] == [(data[0].shape[0], dims[1])]


def test_train_curve_is_reproducible_from_its_seed():
    data = _data()
    run = lambda seed: train_curve(ONE_H, 200, data, optimizer="gd", hidden_lr=4.0,
                                   map_lr=0.05, seed=seed)[1]["train"]
    assert run(5) == run(5)
    assert run(5) != run(6)


@pytest.mark.parametrize("every, steps", [(10, 100), (25, 100), (1, 20)])
def test_train_curve_every_subsamples_the_record(every, steps):
    """`every` thins the curve; the final step is always kept so the reported
    endpoint is the endpoint."""
    _, hist = train_curve(ONE_H, steps, _data(), optimizer="gd", hidden_lr=4.0,
                          map_lr=0.05, every=every, seed=0)
    assert hist["step"] == [s for s in range(steps + 1) if s % every == 0 or s == steps]


def test_train_curve_runs_a_different_flow_on_each_timescale():
    """The two timescales are different problems -- the stalks have to RELAX
    between map steps -- so gd on the stalks with anything on the maps is the
    pairing that has to be expressible."""
    data = _data()
    _, hist = train_curve(ONE_H, 300, data, hidden_optimizer="gd", hidden_lr=4.0,
                          map_optimizer="momentum", map_lr=0.005,
                          map_hparams={"momentum": 0.9}, seed=0)
    assert hist["train"][-1] < hist["train"][0]


def test_train_curve_weight_decay_bounds_the_parameter_flow():
    """`weight_decay` reaches train_joint's map_weight_decay, the mu/2 ||delta||_F^2
    term of the regularized training energy. It matters here specifically: the reduced
    energy is the error divided by 1 + ||W_1||^2, so descent can lower the objective by
    inflating the output map instead of fitting, and this is what bounds that. Assert
    the mechanism (a smaller settled ||W_1||) rather than a tuned number."""
    data = _data()
    run = lambda wd: train_curve(ONE_H, 1500, data, optimizer="gd", hidden_lr=4.0,
                                 map_lr=0.05, weight_decay=wd, seed=0)[1]

    free, decayed = run(0.0), run(1e-2)
    assert decayed["wnorm"][-1] < free["wnorm"][-1]
    assert free["wnorm"][-1] > free["wnorm"][0]        # unbounded, the gain grows
    # and it is a genuine pass-through, not a silently dropped keyword
    assert decayed["train"][-1] != free["train"][-1]


def test_train_curve_rejects_a_hyperparameter_the_flow_ignores():
    """Silently dropping it would make an optimizer comparison meaningless."""
    with pytest.raises(ValueError, match="takes no"):
        train_curve(ONE_H, 5, _data(), optimizer="gd", map_hparams={"momentum": 0.9})


def test_train_curve_puts_a_different_cost_on_the_output_edge():
    """Cross-entropy does not fit the discrepancy framework, so it arrives as a
    per-edge cost on the last edge only -- every other edge stays squared.

    The recorded "train"/"test" curves default to MSE, so left on that default under
    a cross-entropy cost they are NOT the objective being descended: the logits grow
    away from {0, 1} and the recorded MSE rises while the run is going well. Hence
    the objective is checked here directly; `loss=bce` is what makes the curve report
    it, in the next test.
    """
    g = torch.Generator().manual_seed(0)
    X = torch.randn(24, 2, generator=g, dtype=F64)
    Y = (X.sum(dim=-1, keepdim=True) > 0).to(F64)
    data = (X, Y, X, Y)
    dims = [2, 8, 1]
    ce = CrossEntropyLoss("sigmoid")
    cost = {len(dims) - 2: ce}

    torch.manual_seed(0)
    before = ce.energy(forward(feedforward_sheaf(dims), X).detach(), Y).mean()
    sh, hist = train_curve(dims, 600, data, optimizer="gd", hidden_lr=4.0,
                           map_lr=0.05, cost=cost, seed=0)
    logits = forward(sh, X).detach()

    assert ce.energy(logits, Y).mean() < before
    assert ((logits > 0).to(F64) == Y).to(F64).mean() > 0.8
    assert hist["train"][-1] > hist["train"][0]   # the MSE record, not the objective


def test_train_curve_loss_makes_the_curve_report_the_objective():
    """The same run as above, with `loss=bce`: the curve now FALLS. `cost` picks the
    energy being descended and `loss` picks what the record reports, so a
    cross-entropy run has to set both -- that is the whole point of the parameter."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(24, 2, generator=g, dtype=F64)
    Y = (X.sum(dim=-1, keepdim=True) > 0).to(F64)
    data = (X, Y, X, Y)
    dims = [2, 8, 1]
    cost = {len(dims) - 2: CrossEntropyLoss("sigmoid")}

    sh, hist = train_curve(dims, 600, data, optimizer="gd", hidden_lr=4.0,
                           map_lr=0.05, cost=cost, loss=bce, seed=0)

    assert hist["train"][-1] < hist["train"][0]
    # and it is the sheaf that came back, read through the loss that was passed
    assert bce(forward(sh, X), Y).item() == pytest.approx(hist["train"][-1])


def test_the_activation_is_the_same_sheaf_in_the_map_or_in_the_cost():
    """Two places to put a final sigmoid, and they are one construction.

    Theoretically it belongs to the restriction map, sigmoid(W h + b), priced by plain
    squared error -- legal, but the map is then smooth rather than CPWA and is carried
    by its Jacobian as a local adjoint. In practice the map stays affine and the sigmoid
    moves into ActivatedSquaredLoss, which is what lets TRAINING price the same edge in
    the numerically stable logit domain. Same energy, same gradient, either way.
    """
    torch.manual_seed(0)
    dims = [2, 6, 3]
    practical = feedforward_sheaf(dims)                        # affine map + cost
    theoretical = feedforward_sheaf(dims)                      # sigmoid map + squared
    theoretical.source_maps[-1] = RestrictionMap(dims[-2], dims[-1], activation="sigmoid")
    theoretical.load_state_dict(practical.state_dict())        # identical parameters

    g = torch.Generator().manual_seed(1)
    state = [torch.randn(5, dims[0], generator=g, dtype=F64),
             torch.randn(5, dims[1], generator=g, dtype=F64),
             torch.rand(5, dims[2], generator=g, dtype=F64)]
    cost = {len(dims) - 2: ActivatedSquaredLoss("sigmoid")}

    assert torch.allclose(theoretical.energy(state), practical.energy(state, cost=cost),
                          atol=1e-15)
    for a, b in zip(theoretical.energy_gradient(state),
                    practical.energy_gradient(state, cost=cost)):
        assert torch.allclose(a, b, atol=1e-15)

    # and it is genuinely the activation doing it: without the cost they disagree
    assert not torch.allclose(theoretical.energy(state), practical.energy(state))


def test_relax_under_an_activated_output_cost_settles_on_the_probability():
    """The classification prediction regime. Under the default squared cost the output
    vertex holds the LOGIT; pricing the last edge with ActivatedSquaredLoss recovers the
    final activation that could not be a restriction map, so the relaxed output is
    sigmoid(forward) and the energy still reaches zero -- a genuine global section."""
    torch.manual_seed(0)
    dims = [2, 8, 1]
    sh = feedforward_sheaf(dims)
    X = torch.randn(6, 2, generator=torch.Generator().manual_seed(1), dtype=F64)
    logits = forward(sh, X).detach()

    plain = relax(sh, X, steps=4000, tol=1e-20)
    assert torch.allclose(plain.x[-1], logits, atol=1e-8)

    cost = {len(dims) - 2: ActivatedSquaredLoss("sigmoid")}
    activated = relax(sh, X, steps=4000, tol=1e-20, cost=cost)
    assert torch.allclose(activated.x[-1], torch.sigmoid(logits), atol=1e-8)
    assert float(activated.energies[-1]) < 1e-18        # zero energy: a global section
    # the two regimes genuinely disagree -- the point of the cost
    assert not torch.allclose(activated.x[-1], plain.x[-1], atol=1e-3)


def test_curves_record_a_validation_split_when_asked():
    """What makes honest early stopping possible without checkpointing: a third curve
    sampled at the same steps, so the stopping step is chosen on `val` and the number
    reported at it comes from `test`."""
    Xa, Ya, Xb, Yb = _data()
    Xv, Yv = _data(seed=7)[2:]
    for curve, kw in ((train_curve, dict(optimizer="gd", hidden_lr=4.0, map_lr=0.05)),
                      (backprop_curve, dict(lr=1e-2))):
        _, plain = curve(ONE_H, 200, (Xa, Ya, Xb, Yb), seed=0, **kw)
        _, with_val = curve(ONE_H, 200, (Xa, Ya, Xb, Yb), seed=0, val=(Xv, Yv), **kw)
        assert "val" not in plain                       # absent unless asked for
        assert len(with_val["val"]) == len(with_val["step"])
        assert with_val["train"] == plain["train"]      # recording it moves nothing
        assert with_val["val"] != with_val["test"]      # a genuinely different split


def test_train_curve_inner_steps_reaches_train_joint():
    """`inner_steps` is the other form of the two-timescale split -- more stalk steps per
    map step, rather than one larger stalk step. More relaxation per map move should
    leave the energy no higher at equal outer steps."""
    data = _data()
    kw = dict(optimizer="gd", hidden_lr=2.0, map_lr=0.05, seed=0)
    _, one = train_curve(ONE_H, 150, data, inner_steps=1, **kw)
    _, five = train_curve(ONE_H, 150, data, inner_steps=5, **kw)
    assert one["energy"] != five["energy"]              # it is actually plumbed through
    assert five["energy"][-1] < one["energy"][-1]


def test_train_curve_loss_defaults_to_mse():
    """Adding the parameter must not move any run that does not pass it."""
    data = _data()
    kw = dict(optimizer="gd", hidden_lr=4.0, map_lr=0.05, seed=0)
    default = train_curve(ONE_H, 200, data, **kw)[1]
    explicit = train_curve(ONE_H, 200, data, loss=mse, **kw)[1]
    assert default["train"] == explicit["train"] and default["test"] == explicit["test"]


# --------------------------------------------------------------------------
# backprop_curve -- the control
# --------------------------------------------------------------------------

def test_backprop_curve_starts_from_the_same_sheaf_as_train_curve():
    """This is what makes it a control rather than another experiment: same
    architecture, same initialization, same parameters, only the rule differs."""
    data = _data()
    joint, _ = train_curve(ONE_H, 0, data, seed=11)
    control, _ = backprop_curve(ONE_H, 0, data, seed=11)
    torch.manual_seed(11)
    reference = feedforward_sheaf(ONE_H)
    for a, b, c in zip(joint.parameters(), control.parameters(), reference.parameters()):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_backprop_curve_reduces_the_loss_and_matches_train_curves_history_shape():
    data = _data()
    _, control = backprop_curve(ONE_H, 400, data, lr=0.01, seed=0)
    _, joint = train_curve(ONE_H, 400, data, optimizer="gd", hidden_lr=4.0,
                           map_lr=0.05, seed=0)
    assert {"step", "train", "test", "seconds"} <= set(control)
    assert control["step"] == joint["step"]       # drawable on one pair of axes
    assert control["train"][-1] < control["train"][0]


def test_backprop_curve_takes_a_custom_loss():
    data = _data()
    _, hist = backprop_curve(ONE_H, 100, data, lr=0.01, seed=0,
                             loss=lambda p, t: (p - t).abs().mean())
    assert hist["train"][-1] < hist["train"][0]
