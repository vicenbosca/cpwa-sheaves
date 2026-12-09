"""sheaf.graph.Graph."""

import pytest

from sheaf import Graph


def test_constructors():
    assert Graph.path(4).edges == ((0, 1), (1, 2), (2, 3))
    assert Graph.cycle(3).edges == ((0, 1), (1, 2), (2, 0))
    assert Graph.grid(2, 3).edges == ((0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5))


def test_free_and_stubborn_vertices():
    g = Graph(5, [(0, 1), (1, 2)], stubborn=[4, 0])
    assert g.n_vertices == 5 and g.n_edges == 2
    assert g.stubborn_vertices == (0, 4) and g.free_vertices == (1, 2, 3)
    assert Graph.path(3).free_vertices == (0, 1, 2)


@pytest.mark.parametrize("edges, stubborn", [([(0, 0)], ()),            # a loop
                                             ([(0, 1), (1, 0)], ()),    # two edges on a pair
                                             ([(0, 3)], ()),            # no vertex 3
                                             ([(0, 1)], [3])])
def test_invalid_graphs_raise(edges, stubborn):
    with pytest.raises(ValueError):
        Graph(3, edges, stubborn)
