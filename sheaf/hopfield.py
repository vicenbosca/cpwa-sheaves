"""The central-unit sheaf: an associative memory for +-1 patterns.

The patterns xi^1, ..., xi^P in {-1, +1}^N are the rows of Xi (P, N). The graph is
K_{N,1} plus two anchors: visible vertices 0..N-1 with stalk R (the pixels x_i), the
hub N with stalk R^P (the hidden code z), and the anchors N+1 (cap) and N+2 (wall),
stubborn at 0. Edge i joins pixel i to the hub with stalk R^2; the last two edges
join the hub to the anchors with stalk R^P. The maps are

    pixel side of e_i    (x_i, lam |x_i|)         = W1 relu(W0 x_i)
    hub side of e_i      (sum_k xi^k_i z_k, lam)  (affine)
    hub side of e_c      omega min(|z|, c)        (four ReLU units per coordinate)
    hub side of e_w      sqrt(zeta) relu(-z)
    anchor sides         identity

with the L1 potential on e_c and the squared one elsewhere, so the energy is

    V(x, z) = sum_i [ 1/2 (x_i - sum_k xi^k_i z_k)^2 + lam^2 / 2 (|x_i| - 1)^2 ]
              + omega sum_k min(|z_k|, c) + zeta / 2 sum_k relu(-z_k)^2.

The pair (xi^k, b_k), with b_k the k-th basis vector, is a strict local minimizer
of V with V = omega c.

`infer` has one step size for every free vertex. To give the code its own step,
the hub vertex holds h = s z and every map on it reads h / s: the energy is the
same function of z, and a step lr on the hub is a step lr / s^2 on z.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .graph import Graph
from .infer import infer
from .maps import RestrictionMap
from .potentials import L1Potential
from .sheaf import CellularSheaf

DTYPE = torch.float64

# The constants of the paper's digit experiments.
LAM, OMEGA, CAP, ZETA, S = 0.05, 1.5, 0.35, 10.0, 6.0
# Retrieval: the code alone with the pixels pinned at the cue, then every vertex but
# the anchors. lr is the step on the pixels; the code moves at lr / s^2.
PHASE1 = dict(optimizer="gd", lr=0.02, steps=2000)
PHASE2 = dict(optimizer="gd", lr=0.02, steps=2000)


@dataclass
class Memory:
    """A built central-unit sheaf and what retrieval needs to run on it."""
    sheaf: CellularSheaf
    cost: dict                      # edge index -> potential (the cap edge is L1)
    n_pixels: int
    n_patterns: int
    hub: int                        # vertex index of the hub
    s: float                        # the hub holds s z


def pixel_map(lam=LAM):
    """(x, lam |x|) as W1 relu(W0 x): two ReLU units relu(x), relu(-x), a linear output."""
    F = RestrictionMap(1, 2, (2,), activation="linear")
    with torch.no_grad():
        F.layers[0].weight.copy_(torch.tensor([[1.0], [-1.0]], dtype=DTYPE))
        F.layers[0].bias.zero_()
        F.layers[1].weight.copy_(torch.tensor([[1.0, -1.0], [lam, lam]], dtype=DTYPE))
        F.layers[1].bias.zero_()
    return F.requires_grad_(False)


def code_map(xi_i, lam=LAM, s=S):
    """(sum_k xi^k_i z_k, lam) read off a hub holding s z. xi_i (P,) holds the values
    pixel i takes across the stored patterns: this is where the memory is written."""
    G = RestrictionMap(len(xi_i), 2, (), activation="linear")
    with torch.no_grad():
        G.layers[0].weight.zero_()
        G.layers[0].weight[0] = xi_i / s
        G.layers[0].bias.copy_(torch.tensor([0.0, lam], dtype=DTYPE))
    return G.requires_grad_(False)


def capped_map(P, weight, cap):
    """weight * min(|h|, cap) coordinatewise, from four ReLU units per coordinate:
    relu(h) - relu(h - cap) + relu(-h) - relu(-h - cap). On a hub holding h = s z,
    weight = omega / s and cap = c s give omega min(|z|, c)."""
    C = RestrictionMap(P, P, (4 * P,), activation="linear")
    eye, zero = torch.eye(P, dtype=DTYPE), torch.zeros(P, dtype=DTYPE)
    cut = torch.full((P,), cap, dtype=DTYPE)
    with torch.no_grad():
        C.layers[0].weight.copy_(torch.cat([eye, eye, -eye, -eye]))
        C.layers[0].bias.copy_(torch.cat([zero, -cut, zero, -cut]))
        C.layers[1].weight.copy_(weight * torch.cat([eye, -eye, eye, -eye], dim=1))
        C.layers[1].bias.zero_()
    return C.requires_grad_(False)


def wall_map(P, zeta=ZETA, s=S):
    """sqrt(zeta) relu(-z), read off a hub holding s z."""
    W = RestrictionMap(P, P, (), activation="relu")
    with torch.no_grad():
        W.layers[0].weight.copy_(-(zeta ** 0.5 / s) * torch.eye(P, dtype=DTYPE))
        W.layers[0].bias.zero_()
    return W.requires_grad_(False)


def central_unit(Xi, *, lam=LAM, omega=OMEGA, cap=CAP, zeta=ZETA, s=S):
    """The central-unit sheaf storing the rows of Xi (P, N)."""
    Xi = torch.as_tensor(Xi, dtype=DTYPE)
    P, n = Xi.shape
    hub, cap_anchor, wall_anchor = n, n + 1, n + 2
    edges = [(v, hub) for v in range(n)] + [(hub, cap_anchor), (hub, wall_anchor)]
    graph = Graph(n + 3, edges, stubborn=[cap_anchor, wall_anchor])
    sheaf = CellularSheaf(graph, vertex_dim=[1] * n + [P, P, P],
                          edge_dim=[2] * n + [P, P])
    for v in range(n):
        sheaf.source_maps[v] = pixel_map(lam)
        sheaf.target_maps[v] = code_map(Xi[:, v], lam, s)
    sheaf.source_maps[n] = capped_map(P, omega / s, cap * s)
    sheaf.source_maps[n + 1] = wall_map(P, zeta, s)
    for e in (n, n + 1):
        sheaf.target_maps[e] = RestrictionMap(P, P, identity=True)
    return Memory(sheaf=sheaf, cost={n: L1Potential()}, n_pixels=n, n_patterns=P,
                  hub=hub, s=s)


def state(mem, x, z=None):
    """The vertex list for pixels x (B, N) and code z (B, P), zero if omitted;
    the anchors at zero."""
    x = torch.as_tensor(x, dtype=DTYPE)
    B, P = x.shape[0], mem.n_patterns
    h = torch.zeros(B, P, dtype=DTYPE) if z is None else mem.s * torch.as_tensor(z, dtype=DTYPE).expand(B, P)
    return ([x[:, v:v + 1] for v in range(mem.n_pixels)] + [h.clone()]
            + [torch.zeros(B, P, dtype=DTYPE), torch.zeros(B, P, dtype=DTYPE)])


def energy(mem, x, z):
    """V(x, z) for pixels x (B, N) and codes z (B, P), one value per row."""
    return mem.sheaf.energy(state(mem, x, z), cost=mem.cost)


def read(x):
    """The sign read-out, with an exact 0 read as +1."""
    return torch.where(x >= 0, 1.0, -1.0).to(DTYPE)


@dataclass
class Retrieval:
    """bits: (B, N) read-out; x: (B, N) pixels and z: (B, P) codes at the end.
    With record=True, xs (T, B, N) and zs (T, B, P) hold every step of both phases
    (T = steps1 + steps2 + 1), the end of phase 1 at index steps1."""
    bits: torch.Tensor
    x: torch.Tensor
    z: torch.Tensor
    xs: torch.Tensor = None
    zs: torch.Tensor = None


def retrieve(mem, cues, *, phase1=PHASE1, phase2=PHASE2, record=False):
    """Retrieve from cues (B, N): phase 1 relaxes the code with the pixels pinned at
    the cue, starting from z = 0; phase 2 relaxes pixels and code together. The
    anchors stay pinned throughout."""
    n = mem.n_pixels
    pixels = lambda xs: torch.cat(list(xs[:n]), dim=-1)
    code = lambda xs: xs[mem.hub] / mem.s
    r1 = infer(mem.sheaf, state(mem, cues), free=[mem.hub], cost=mem.cost,
               record=record, **phase1)
    r2 = infer(mem.sheaf, r1.x, free=list(range(n + 1)), cost=mem.cost,
               record=record, **phase2)
    out = Retrieval(read(pixels(r2.x)), pixels(r2.x), code(r2.x))
    if record:
        path = r1.trajectory + r2.trajectory[1:]
        out.xs = torch.stack([pixels(f) for f in path])
        out.zs = torch.stack([code(f) for f in path])
    return out
