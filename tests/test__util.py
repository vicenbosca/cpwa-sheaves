"""Tests for sheaf._util: in_form (list-or-dense layout) and frozen_grad."""

import pytest
import torch
import torch.nn as nn

from sheaf._util import frozen_grad, in_form


# -- in_form ----------------------------------------------------------------

def test_in_form_dense_stacks_on_vertex_axis():
    vals = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]), torch.tensor([5.0, 6.0])]
    out = in_form(vals, is_dense=True)
    assert torch.equal(out, torch.stack(vals, dim=-2))
    assert out.shape == (3, 2)


def test_in_form_list_returns_list_unchanged():
    vals = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    out = in_form(vals, is_dense=False)
    assert isinstance(out, list)
    assert out == vals


def test_in_form_roundtrips_with_isinstance_check():
    dense = torch.randn(4, 3)
    is_dense = not isinstance(dense, (list, tuple))
    vals = list(dense.unbind(dim=-2))
    out = in_form(vals, is_dense)
    assert torch.equal(out, dense)

    as_list = list(dense.unbind(dim=-2))
    is_dense = not isinstance(as_list, (list, tuple))
    out = in_form(vals, is_dense)
    assert isinstance(out, list)


# -- frozen_grad --------------------------------------------------------------

def test_frozen_grad_disables_and_restores():
    module = nn.Linear(2, 2)
    assert module.weight.requires_grad and module.bias.requires_grad
    with frozen_grad(module):
        assert not module.weight.requires_grad
        assert not module.bias.requires_grad
    assert module.weight.requires_grad and module.bias.requires_grad


def test_frozen_grad_preserves_already_frozen_params():
    module = nn.Linear(2, 2)
    module.weight.requires_grad_(False)
    with frozen_grad(module):
        assert not module.weight.requires_grad
        assert not module.bias.requires_grad
    assert not module.weight.requires_grad
    assert module.bias.requires_grad


def test_frozen_grad_restores_on_exception():
    module = nn.Linear(2, 2)
    with pytest.raises(RuntimeError):
        with frozen_grad(module):
            assert not module.weight.requires_grad
            raise RuntimeError("boom")
    assert module.weight.requires_grad and module.bias.requires_grad
