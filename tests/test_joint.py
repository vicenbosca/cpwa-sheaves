"""sheaf.joint.train_joint."""

import pytest
import torch

from sheaf import CellularSheaf, Graph, train_joint

D = torch.float64


def _sheaf(seed=0):
    """Vertices 0 and 2 hold data, vertex 1 is hidden."""
    torch.manual_seed(seed)
    g = Graph(3, [(0, 1), (1, 2)], stubborn=[0, 2])
    return CellularSheaf(g, vertex_dim=2, edge_dim=3, hidden_dims=[4])


def _patterns(M=5):
    torch.manual_seed(100)
    return torch.randn(M, 3, 2, dtype=D)


def test_storage_drives_the_energy_to_zero():
    torch.manual_seed(1)
    g = Graph(3, [(0, 2), (1, 2)], stubborn=[0, 1])
    sh = CellularSheaf(g, vertex_dim=1, edge_dim=4, hidden_dims=[8])
    patterns = torch.tensor([[[1.], [1.], [0.]], [[1.], [-1.], [0.]]], dtype=D)
    res = train_joint(sh, patterns, steps=1000, hidden_optimizer="gd", hidden_lr=0.5,
                      map_optimizer="adam", map_lr=0.02)
    assert res.energies[-1] < 1e-10 and res.codes[0].shape == (2, 1)


@pytest.mark.parametrize("update", ["sequential", "simultaneous"])
def test_one_step_is_the_stated_update(update):
    sh, pats = _sheaf(), _patterns()
    torch.manual_seed(7)
    code = torch.randn(5, 2, dtype=D)                   # what train_joint draws after seed 7
    params = [p.detach().clone() for p in sh.parameters()]
    x = [pats[:, 0], code.clone().requires_grad_(True), pats[:, 2]]
    sh.energy(x).mean().backward()
    want_code = code - 0.1 * x[1].grad
    grads = [p.grad.clone() for p in sh.parameters()]
    if update == "sequential":                          # the map gradient at the new code
        sh.zero_grad()
        sh.energy([pats[:, 0], want_code, pats[:, 2]]).mean().backward()
        grads = [p.grad.clone() for p in sh.parameters()]
    sh.zero_grad()
    torch.manual_seed(7)
    res = train_joint(sh, pats, steps=1, hidden_optimizer="gd", hidden_lr=0.1,
                      map_optimizer="gd", map_lr=0.05, update=update)
    assert torch.allclose(res.codes[0], want_code, atol=1e-15)
    for p, p0, g in zip(sh.parameters(), params, grads):
        assert torch.allclose(p.detach(), p0 - 0.05 * g, atol=1e-15)


def test_the_hook_and_record_see_every_step_and_change_nothing():
    kw = dict(steps=7, hidden_optimizer="gd", hidden_lr=0.1, map_optimizer="adam", map_lr=0.01)
    pats = _patterns()
    sh = _sheaf()
    torch.manual_seed(3)
    plain = train_joint(sh, pats, **kw).energies
    sh, calls, seen = _sheaf(), [], []
    torch.manual_seed(3)
    res = train_joint(sh, pats, **kw, before_map_step=lambda s, c: calls.append(s is sh),
                      record=lambda: seen.append(1) or len(seen))
    assert torch.equal(plain, res.energies) and calls == [True] * 7
    assert res.trajectory == list(range(1, 9))
    with pytest.raises(ValueError):
        train_joint(sh, pats, steps=1, update="jacobi")
