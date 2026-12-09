"""Oriented graphs whose vertices are free or stubborn."""

from __future__ import annotations


class Graph:
    """An oriented graph on the vertices 0, ..., n - 1.

    Each edge (u, v) has source u and target v, and the order of `edges` is the edge
    index the sheaf uses. Stubborn vertices are held at their values by `infer` and
    carry the data in `train_joint`; the others are free.
    """

    def __init__(self, n_vertices, edges, stubborn=()):
        self.n_vertices = int(n_vertices)
        self.edges = tuple((int(u), int(v)) for u, v in edges)
        self.stubborn = frozenset(int(v) for v in stubborn)
        labels = [v for e in self.edges for v in e] + list(self.stubborn)
        if any(not 0 <= v < self.n_vertices for v in labels):
            raise ValueError(f"vertices are labelled 0, ..., {self.n_vertices - 1}")
        if any(u == v for u, v in self.edges) or \
                len({frozenset(e) for e in self.edges}) < len(self.edges):
            raise ValueError("an edge joins two distinct vertices, at most one edge per pair")

    @property
    def n_edges(self):
        return len(self.edges)

    @property
    def free_vertices(self):
        return tuple(v for v in range(self.n_vertices) if v not in self.stubborn)

    @property
    def stubborn_vertices(self):
        return tuple(sorted(self.stubborn))

    @classmethod
    def path(cls, n, stubborn=()):
        """The edges (i, i + 1)."""
        return cls(n, [(i, i + 1) for i in range(n - 1)], stubborn)

    @classmethod
    def cycle(cls, n, stubborn=()):
        """The edges (i, i + 1 mod n)."""
        return cls(n, [(i, (i + 1) % n) for i in range(n)], stubborn)

    @classmethod
    def grid(cls, rows, cols, stubborn=()):
        """The 4-connected grid, vertex r * cols + c; each vertex points right, then down."""
        edges = []
        for r in range(rows):
            for c in range(cols):
                v = r * cols + c
                if c + 1 < cols:
                    edges.append((v, v + 1))
                if r + 1 < rows:
                    edges.append((v, v + cols))
        return cls(rows * cols, edges, stubborn)
