"""Tests for sheaf.maps.RestrictionMap: shapes, init, explicit Jacobian."""

import pytest
import torch

from sheaf.maps import RestrictionMap


# -- construction -----------------------------------------------------------

def test_depth_and_layers():
    assert RestrictionMap(2, 2).depth == 1                    # single ReLU layer
    assert RestrictionMap(2, 2, hidden_dims=3).depth == 2
    assert RestrictionMap(2, 2, hidden_dims=[3, 4]).depth == 3


def test_hidden_dims_normalized():
    assert RestrictionMap(2, 2, hidden_dims=3).hidden_dims == (3,)
    assert RestrictionMap(2, 2, hidden_dims=[3, 4]).hidden_dims == (3, 4)
    assert RestrictionMap(2, 2).hidden_dims == ()


def test_bad_dims_raise():
    with pytest.raises(ValueError):
        RestrictionMap(0, 2)
    with pytest.raises(ValueError):
        RestrictionMap(2, 0)
    with pytest.raises(ValueError):
        RestrictionMap(2, 2, hidden_dims=[3, 0])


# -- forward ----------------------------------------------------------------

@pytest.mark.parametrize("hidden", [(), 4, [4, 5]])
def test_forward_shapes(hidden):
    m = RestrictionMap(3, 2, hidden_dims=hidden)
    assert m(torch.randn(3, dtype=torch.float64)).shape == (2,)          # unbatched
    assert m(torch.randn(7, 3, dtype=torch.float64)).shape == (7, 2)     # batched
    assert m(torch.randn(4, 7, 3, dtype=torch.float64)).shape == (4, 7, 2)  # multi-batch


def test_scalar_stalk_in_dim_one():
    m = RestrictionMap(1, 5, hidden_dims=8)
    out = m(torch.randn(10, 1, dtype=torch.float64))
    assert out.shape == (10, 5)


def test_forward_dtype_float64():
    m = RestrictionMap(2, 2, hidden_dims=2)
    assert m(torch.randn(2, dtype=torch.float64)).dtype == torch.float64
    assert all(p.dtype == torch.float64 for p in m.parameters())


def test_single_layer_is_relu_clamped():
    # hidden_dims=() is the single ReLU layer ReLU(Wx + b): output >= 0
    torch.manual_seed(0)
    m = RestrictionMap(3, 4)
    assert not m.is_identity and m.depth == 1
    out = m(torch.randn(50, 3, dtype=torch.float64))
    assert (out >= 0).all()


def test_deep_net_has_linear_output():
    # a deep net has ReLU hidden layers and a LINEAR output -> not clamped at 0
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=[8])
    out = m(torch.randn(50, 3, dtype=torch.float64))
    assert (out < 0).any()


# -- the affine form: activation="linear" ----------------------------------

def test_affine_map_is_exactly_wx_plus_b():
    # hidden_dims=() with activation="linear" is the bare affine map Wx + b
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, activation="linear")
    assert m.depth == 1 and not m.is_identity
    W, b = m.layers[0].weight, m.layers[0].bias
    X = torch.randn(6, 3, dtype=torch.float64)
    assert torch.allclose(m(X), X @ W.T + b, atol=0)        # exact, no ReLU
    assert (m(X) < 0).any()                                  # image is not the positive orthant


def test_affine_jacobian_is_the_constant_weight():
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, activation="linear")
    W = m.layers[0].weight
    X = torch.randn(5, 3, dtype=torch.float64)
    J = m.jacobian(X)
    assert J.shape == (5, 4, 3)
    assert torch.allclose(J, W.expand(5, 4, 3), atol=0)      # same at every point
    x = X[0]
    J_auto = torch.autograd.functional.jacobian(lambda z: m(z), x)
    assert torch.allclose(m.jacobian(x), J_auto, atol=1e-16)


def test_affine_map_has_no_activation_pattern():
    # no ReLU anywhere -> no cells, so the map is globally affine
    m = RestrictionMap(3, 4, activation="linear")
    assert m.activation_pattern(torch.randn(6, 3, dtype=torch.float64)) == []


def test_affine_map_init_is_xavier_zero_bias():
    # the affine map IS a linear output layer, so it gets the linear-output init
    torch.manual_seed(0)
    m = RestrictionMap(4, 3, activation="linear")
    assert torch.count_nonzero(m.layers[0].bias) == 0


def test_deep_net_with_relu_output_is_clamped():
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=[8], activation="relu")
    out = m(torch.randn(50, 3, dtype=torch.float64))
    assert (out >= 0).all()
    assert [mm.shape for mm in m.activation_pattern(torch.randn(6, 3, dtype=torch.float64))] \
        == [(6, 8), (6, 4)]                                  # a mask for the output layer too


def test_activation_validation():
    with pytest.raises(ValueError):
        RestrictionMap(2, 2, activation="tanh")
    with pytest.raises(ValueError):
        RestrictionMap(2, 2, identity=True, activation="linear")  # identity takes no activation


# -- sigmoid output: a map that leaves CPWA, carried by its local adjoint ----

@pytest.mark.parametrize("hidden", [(), [6]])
def test_sigmoid_output_is_the_squashed_affine_map(hidden):
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=hidden, activation="sigmoid")
    x = torch.randn(7, 3, dtype=torch.float64)
    h = x
    for i, layer in enumerate(m.layers):
        h = layer(h)
        h = torch.relu(h) if i < len(m.layers) - 1 else torch.sigmoid(h)
    assert torch.allclose(m(x), h, atol=0, rtol=0)
    assert (m(x) > 0).all() and (m(x) < 1).all()


@pytest.mark.parametrize("hidden", [(), [5, 6]])
def test_sigmoid_jacobian_is_the_local_adjoint(hidden):
    """The explicit Jacobian is what carries a non-CPWA map, so it must still be the
    true derivative -- here phi'(z) = phi(1 - phi) on the output diagonal."""
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=hidden, activation="sigmoid")
    x = torch.randn(3, dtype=torch.float64)
    J_auto = torch.autograd.functional.jacobian(lambda z: m(z), x)
    assert torch.allclose(m.jacobian(x), J_auto, atol=1e-9)
    out, J = m.forward_jacobian(x)
    assert torch.allclose(out, m(x)) and torch.allclose(J, J_auto, atol=1e-9)


def test_sigmoid_output_contributes_no_activation_pattern():
    """A smooth output cuts the input space into no cells, so it reports no mask --
    even though it does contribute a diagonal to the Jacobian."""
    torch.manual_seed(0)
    x = torch.randn(6, 3, dtype=torch.float64)
    deep = RestrictionMap(3, 4, hidden_dims=[8], activation="sigmoid")
    assert [p.shape for p in deep.activation_pattern(x)] == [(6, 8)]   # hidden only
    assert all(((p == 0) | (p == 1)).all() for p in deep.activation_pattern(x))
    assert RestrictionMap(3, 4, activation="sigmoid").activation_pattern(x) == []
    # the Jacobian still sees the output layer: it is not the affine map's
    lone = RestrictionMap(3, 4, activation="sigmoid")
    assert not torch.allclose(lone.jacobian(x), lone.layers[0].weight.expand(6, 4, 3))


# -- fixed scaled identity (the only linear, non-trainable map) -------------

def test_identity_map_is_scaled_identity():
    m = RestrictionMap(3, 3, identity=True, scale=2.0)
    assert m.is_identity
    x = torch.randn(5, 3, dtype=torch.float64)
    assert torch.allclose(m(x), 2.0 * x)                        # exact, no ReLU
    assert torch.allclose(m.jacobian(x[0]), 2.0 * torch.eye(3, dtype=torch.float64))
    assert list(m.parameters()) == []                           # no parameters: non-trainable


def test_identity_default_scale_and_validation():
    m = RestrictionMap(4, 4, identity=True)
    x = torch.randn(4, dtype=torch.float64)
    assert torch.allclose(m(x), x)                              # scale defaults to 1
    with pytest.raises(ValueError):
        RestrictionMap(3, 4, identity=True)                     # requires in_dim == out_dim
    with pytest.raises(ValueError):
        RestrictionMap(3, 3, hidden_dims=[5], identity=True)    # identity takes no hidden_dims


# -- Jacobian (explicit, no autograd) --------------------------------------

def test_jacobian_matches_autograd():
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=[5, 6])
    x = torch.randn(3, dtype=torch.float64)
    J = m.jacobian(x)
    J_auto = torch.autograd.functional.jacobian(lambda z: m(z), x)
    assert J.shape == (4, 3)
    assert torch.allclose(J, J_auto, atol=1e-9)


def test_jacobian_matches_finite_difference():
    torch.manual_seed(1)
    m = RestrictionMap(2, 3, hidden_dims=4)
    x = torch.randn(2, dtype=torch.float64)
    J = m.jacobian(x)
    eps = 1e-6
    for j in range(2):
        dx = torch.zeros(2, dtype=torch.float64)
        dx[j] = eps
        fd = (m(x + dx) - m(x - dx)) / (2 * eps)
        assert torch.allclose(J[:, j], fd, atol=1e-5)


def test_jacobian_batched_matches_per_sample():
    torch.manual_seed(2)
    m = RestrictionMap(3, 2, hidden_dims=[4])
    X = torch.randn(5, 3, dtype=torch.float64)
    Jb = m.jacobian(X)
    assert Jb.shape == (5, 2, 3)
    for i in range(5):
        assert torch.allclose(Jb[i], m.jacobian(X[i]), atol=1e-12)


def test_single_relu_layer_jacobian_is_masked_weight():
    # canonical ReLU(Wx + b): J = diag(1[pre > 0]) @ W
    torch.manual_seed(0)
    m = RestrictionMap(3, 4)                        # single ReLU layer (default)
    x = torch.randn(3, dtype=torch.float64)
    pre = m.layers[0].weight @ x + m.layers[0].bias
    expected = (pre > 0).double().unsqueeze(-1) * m.layers[0].weight
    assert torch.allclose(m.jacobian(x), expected, atol=1e-12)
    J_auto = torch.autograd.functional.jacobian(lambda z: m(z), x)
    assert torch.allclose(m.jacobian(x), J_auto, atol=1e-9)


def test_jacobian_does_not_track_grad():
    m = RestrictionMap(2, 2, hidden_dims=3)
    x = torch.randn(2, dtype=torch.float64, requires_grad=True)
    assert not m.jacobian(x).requires_grad


def test_forward_jacobian_matches_separate():
    torch.manual_seed(0)
    m = RestrictionMap(3, 4, hidden_dims=[5, 6])
    X = torch.randn(7, 3, dtype=torch.float64)
    out, J = m.forward_jacobian(X)
    assert torch.allclose(out, m(X), atol=1e-12)
    assert torch.allclose(J, m.jacobian(X), atol=1e-12)


# -- activation pattern -----------------------------------------------------

def test_activation_pattern_hidden_layers_only():
    # deep net: one {0, 1} mask per ReLU hidden layer, none for the linear output
    m = RestrictionMap(2, 3, hidden_dims=[5, 4])
    X = torch.randn(6, 2, dtype=torch.float64)
    masks = m.activation_pattern(X)
    assert [mm.shape for mm in masks] == [(6, 5), (6, 4)]
    for mm in masks:
        assert set(mm.unique().tolist()) <= {0.0, 1.0}


def test_activation_pattern_single_layer_has_one_mask():
    # the single ReLU layer contributes one mask (its own output)
    m = RestrictionMap(2, 3)
    masks = m.activation_pattern(torch.randn(6, 2, dtype=torch.float64))
    assert [mm.shape for mm in masks] == [(6, 3)]


def test_activation_pattern_identity_is_empty():
    m = RestrictionMap(2, 2, identity=True)
    assert m.activation_pattern(torch.randn(2, dtype=torch.float64)) == []


# -- initialization ---------------------------------------------------------

def test_deep_net_hidden_relu_nonzero_bias_linear_output_zero_bias():
    # deep net: ReLU hidden layer gets He + non-zero uniform bias; the linear
    # output layer gets Xavier + zero bias
    torch.manual_seed(0)
    m = RestrictionMap(4, 3, hidden_dims=[8])
    hb = m.layers[0].bias                                      # hidden (ReLU) layer
    assert torch.any(hb != 0)                                 # NOT collapsed to zero
    assert hb.abs().max() <= 1.0 / (4 ** 0.5) + 1e-12         # within uniform bound
    assert torch.count_nonzero(m.layers[-1].bias) == 0        # linear output bias zero


def test_single_layer_relu_bias_nonzero():
    # the single ReLU layer gets He + non-zero uniform bias
    torch.manual_seed(0)
    m = RestrictionMap(4, 3)
    assert torch.any(m.layers[0].bias != 0)
    assert m.layers[0].bias.abs().max() <= 1.0 / (4 ** 0.5) + 1e-12


def test_reset_parameters_changes_weights():
    torch.manual_seed(0)
    m = RestrictionMap(3, 3, hidden_dims=4)
    w0 = m.layers[0].weight.clone()
    torch.manual_seed(1)
    m.reset_parameters()
    assert not torch.allclose(w0, m.layers[0].weight)
