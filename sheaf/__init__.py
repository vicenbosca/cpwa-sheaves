"""sheaf -- CPWA cellular sheaves: restriction maps that are ReLU networks.

    vertex stalks R^{d_v}, edge stalks R^{d_e}
    restriction maps F_{v <= e}: R^{d_v} -> R^{d_e}   (ReLU networks, or fixed identities)
    coboundary       (delta x)_e = F_{t(e) <= e}(x_{t(e)}) - F_{s(e) <= e}(x_{s(e)})
    energy           V(x) = sum_e phi_e((delta x)_e),  phi_e = 1/2 ||.||^2 by default

Typical use:

    from sheaf import Graph, CellularSheaf, infer
    sheaf = CellularSheaf(Graph(2, [(0, 1)]), vertex_dim=1, edge_dim=3, hidden_dims=[2])
    result = infer(sheaf, x0, optimizer="gd", lr=0.03, steps=1000)   # heat flow

Two constructions live in submodules: `sheaf.network` (a feedforward ReLU network
as a sheaf on a path, trained by joint dynamics) and `sheaf.hopfield` (the
central-unit associative memory).
"""

__version__ = "1.0.0"

from .graph import Graph
from .maps import RestrictionMap
from .potentials import (
    EdgePotential,
    SquaredPotential,
    L1Potential,
    ZeroPotential,
    EdgeLoss,
    DiscrepancyLoss,
    CrossEntropyLoss,
    ActivatedSquaredLoss,
    as_edge_loss,
    SQUARED,
)
from .sheaf import CellularSheaf
from .dynamics import make_optimizer, minimize, OptimizeResult
from .infer import infer, InferResult
from .joint import train_joint, JointTrainResult
from . import hopfield, network

__all__ = [
    "__version__",
    "Graph", "RestrictionMap", "CellularSheaf",
    "EdgePotential", "SquaredPotential", "L1Potential", "ZeroPotential",
    "EdgeLoss", "DiscrepancyLoss", "CrossEntropyLoss", "ActivatedSquaredLoss",
    "as_edge_loss", "SQUARED",
    "make_optimizer", "minimize", "OptimizeResult",
    "infer", "InferResult",
    "train_joint", "JointTrainResult",
    "hopfield", "network",
]
