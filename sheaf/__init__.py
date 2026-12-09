"""CPWA cellular sheaves: restriction maps that are ReLU networks.

    from sheaf import CellularSheaf, Graph, infer
    trap = CellularSheaf(Graph(2, [(0, 1)]), vertex_dim=1, edge_dim=3, hidden_dims=[2])
    result = infer(trap, x0, optimizer="gd", lr=0.03, steps=1000)     # heat flow

`sheaf.network` holds the layered sheaf of a ReLU network, `sheaf.hopfield` the
central-unit associative memory.
"""

from .graph import Graph
from .maps import RestrictionMap
from .potentials import (CrossEntropyLoss, DiscrepancyLoss, EdgeLoss, EdgePotential,
                         L1Potential, SquaredPotential)
from .sheaf import CellularSheaf
from .dynamics import make_optimizer, minimize
from .infer import infer
from .joint import train_joint
from . import hopfield, network

__all__ = ["Graph", "RestrictionMap", "CellularSheaf",
           "EdgePotential", "SquaredPotential", "L1Potential",
           "EdgeLoss", "DiscrepancyLoss", "CrossEntropyLoss",
           "make_optimizer", "minimize", "infer", "train_joint", "hopfield", "network"]
