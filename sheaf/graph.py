"""Graphs for cellular sheaves.

A sheaf lives over a graph G = (V, E) with ORIENTED edges: each edge e = (u, v)
has a source s(e) = u and a target t(e) = v. The orientation fixes the sign of
the coboundary,

    (delta x)_e = F_{t(e)}(x_{t(e)}) - F_{s(e)}(x_{s(e)}).

(Sign: target - source. A global flip would leave the energy, gradient and
Laplacian unchanged, since none of them depend on the sign of delta.)

The graph is SIMPLE: at most one edge per unordered vertex pair (a single
1-cell per pair, carrying one orientation). Vertices are labelled 0, ..., n-1.
Each vertex is either FREE (its value evolves under the dynamics) or STUBBORN
(pinned to fixed data). The free/stubborn split is graph-level metadata honoured
by inference and the joint dynamics; it can be overridden per run (e.g. to pin a
retrieval cue) via `with_stubborn`.

Stalk dimensions (d_v, d_e) are NOT stored here -- they belong to the sheaf,
which attaches restriction maps to this structure.
"""

from __future__ import annotations

import torch


def _is_int_valued(x):
    """True iff x is a number equal to its integer value (e.g. 3, numpy int, 3.0)."""
    try:
        return int(x) == x
    except (TypeError, ValueError):
        return False


def _check_n_vertices(n):
    """Validate and normalize the vertex count to a positive plain int."""
    if isinstance(n, bool) or not _is_int_valued(n) or int(n) <= 0:
        raise ValueError(f"n_vertices must be a positive integer, got {n!r}")
    return int(n)


def _check_vertex(v, n_vertices):
    """Validate and normalize a vertex label to a plain int in [0, n_vertices)."""
    if isinstance(v, bool) or not _is_int_valued(v):
        raise ValueError(f"vertex label must be an integer, got {v!r}")
    v = int(v)
    if not (0 <= v < n_vertices):
        raise ValueError(f"vertex {v} outside [0, {n_vertices})")
    return v


class Graph:
    """A simple oriented graph with a free/stubborn labelling of its vertices."""

    def __init__(self, n_vertices, edges, stubborn=None):
        """
        Args:
            n_vertices: number of vertices n; labels are 0, ..., n-1.
            edges: iterable of (u, v) oriented edges (u = source, v = target).
                Order is preserved and fixes the edge indexing used downstream
                (edge_index, and the per-edge restriction maps in the sheaf).
                At most one edge per unordered pair {u, v}.
            stubborn: iterable of stubborn (pinned) vertex indices.
                Default: none (all vertices free).
        """
        n_vertices = _check_n_vertices(n_vertices)

        checked = []
        seen = set()
        for e in edges:
            e = tuple(e)
            if len(e) != 2:
                raise ValueError(f"each edge must be a (u, v) pair, got {e}")
            u = _check_vertex(e[0], n_vertices)
            v = _check_vertex(e[1], n_vertices)
            if u == v:
                raise ValueError(f"self-loops are not allowed, got edge {(u, v)}")
            pair = frozenset((u, v))
            if pair in seen:
                raise ValueError(
                    f"duplicate edge on vertex pair ({u}, {v}); at most one edge "
                    f"per unordered pair is allowed")
            seen.add(pair)
            checked.append((u, v))

        if stubborn is None:
            stubborn = frozenset()
        else:
            stubborn = frozenset(_check_vertex(v, n_vertices) for v in stubborn)

        self.n_vertices = n_vertices
        self.edges = tuple(checked)
        self.stubborn = stubborn

    # -- basic structure ---------------------------------------------------

    @property
    def n_edges(self):
        return len(self.edges)

    @property
    def sources(self):
        """Source vertex of each edge, in edge order."""
        return tuple(u for u, _ in self.edges)

    @property
    def targets(self):
        """Target vertex of each edge, in edge order."""
        return tuple(v for _, v in self.edges)

    def neighbors(self, v):
        """Vertices adjacent to v (either orientation), sorted."""
        v = _check_vertex(v, self.n_vertices)
        nb = set()
        for a, b in self.edges:
            if a == v:
                nb.add(b)
            elif b == v:
                nb.add(a)
        return sorted(nb)

    def incident_edges(self, v):
        """Indices of the edges incident to v (either orientation), ascending."""
        v = _check_vertex(v, self.n_vertices)
        return tuple(e for e, (a, b) in enumerate(self.edges) if a == v or b == v)

    def degree(self, v):
        """Number of edges incident to v (either orientation)."""
        return len(self.incident_edges(v))

    # -- free / stubborn ---------------------------------------------------

    @property
    def free_vertices(self):
        return tuple(v for v in range(self.n_vertices) if v not in self.stubborn)

    @property
    def stubborn_vertices(self):
        return tuple(sorted(self.stubborn))

    def is_stubborn(self, v):
        return _check_vertex(v, self.n_vertices) in self.stubborn

    def is_free(self, v):
        return _check_vertex(v, self.n_vertices) not in self.stubborn

    def with_stubborn(self, stubborn):
        """Return a copy of this graph with a different stubborn set.

        The base graph is unchanged -- use this to pin a retrieval cue without
        mutating the shared structure.
        """
        return type(self)(self.n_vertices, self.edges, stubborn=stubborn)

    # -- torch bridges (device-agnostic) -----------------------------------

    def edge_index(self, device=None):
        """Oriented edges as a (2, n_edges) long tensor: row 0 = sources, row 1 = targets."""
        return torch.tensor([self.sources, self.targets],
                            dtype=torch.long, device=device)

    def free_mask(self, device=None):
        """Boolean (n_vertices,) tensor, True at free vertices."""
        mask = torch.ones(self.n_vertices, dtype=torch.bool, device=device)
        if self.stubborn:
            mask[list(self.stubborn)] = False
        return mask

    def stubborn_mask(self, device=None):
        """Boolean (n_vertices,) tensor, True at stubborn vertices."""
        return ~self.free_mask(device=device)

    # -- standard constructors ---------------------------------------------

    @classmethod
    def complete(cls, n, stubborn=None):
        """Complete graph K_n: every pair (i, j) with i < j, oriented i -> j."""
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        return cls(n, edges, stubborn=stubborn)

    @classmethod
    def path(cls, n, stubborn=None):
        """Path P_n: edges (i, i+1), oriented left to right."""
        edges = [(i, i + 1) for i in range(n - 1)]
        return cls(n, edges, stubborn=stubborn)

    @classmethod
    def cycle(cls, n, stubborn=None):
        """Cycle C_n: the path P_n plus the closing edge (n-1, 0)."""
        if n < 3:
            raise ValueError(f"cycle needs n >= 3, got {n}")
        edges = [(i, (i + 1) % n) for i in range(n)]
        return cls(n, edges, stubborn=stubborn)

    @classmethod
    def complete_bipartite(cls, n_left, n_right, stubborn=None):
        """Complete bipartite graph K_{n_left, n_right}, oriented left -> right.

        The left block is 0, ..., n_left-1 and the right block follows it, so the
        right vertices are the LAST n_right labels. Every left vertex is joined to
        every right vertex and to nothing else. K_{1, n} is the star.

        Edges are listed left-major, so the edges out of left vertex i form the
        contiguous block [i * n_right, (i + 1) * n_right).
        """
        n_left = _check_n_vertices(n_left)
        n_right = _check_n_vertices(n_right)
        edges = [(i, n_left + j) for i in range(n_left) for j in range(n_right)]
        return cls(n_left + n_right, edges, stubborn=stubborn)

    @classmethod
    def grid(cls, rows, cols, stubborn=None):
        """4-connected grid with row-major labels v = r * cols + c.

        Edges are oriented toward the increasing index: (v, right) and (v, down).
        """
        def idx(r, c):
            return r * cols + c

        edges = []
        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    edges.append((idx(r, c), idx(r, c + 1)))
                if r + 1 < rows:
                    edges.append((idx(r, c), idx(r + 1, c)))
        return cls(rows * cols, edges, stubborn=stubborn)

    def __repr__(self):
        return (f"Graph(n_vertices={self.n_vertices}, n_edges={self.n_edges}, "
                f"n_stubborn={len(self.stubborn)})")
