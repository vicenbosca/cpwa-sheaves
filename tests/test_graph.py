"""Tests for sheaf.graph.Graph: structure, free/stubborn roles, constructors."""

import pytest
import torch

from sheaf.graph import Graph


# -- construction & validation --------------------------------------------

def test_basic_construction():
    g = Graph(3, [(0, 1), (1, 2)])
    assert g.n_vertices == 3
    assert g.n_edges == 2
    assert g.edges == ((0, 1), (1, 2))
    assert g.stubborn == frozenset()


def test_edges_are_normalized_to_tuples():
    g = Graph(2, [[0, 1]])            # list edge accepted
    assert g.edges == ((0, 1),)
    assert isinstance(g.edges[0], tuple)


def test_empty_edge_list_is_allowed():
    g = Graph(3, [])
    assert g.n_edges == 0
    assert g.neighbors(0) == []
    assert g.degree(0) == 0


@pytest.mark.parametrize("n", [0, -1])
def test_nonpositive_n_vertices_raises(n):
    with pytest.raises(ValueError):
        Graph(n, [])


def test_vertex_out_of_range_raises():
    with pytest.raises(ValueError):
        Graph(2, [(0, 2)])


def test_self_loop_raises():
    with pytest.raises(ValueError):
        Graph(2, [(1, 1)])


def test_duplicate_oriented_edge_raises():
    with pytest.raises(ValueError):
        Graph(3, [(0, 1), (0, 1)])


def test_reversed_edge_is_a_duplicate():
    # simple graph: at most one edge per unordered pair
    with pytest.raises(ValueError):
        Graph(2, [(0, 1), (1, 0)])


def test_malformed_edge_raises():
    with pytest.raises(ValueError):
        Graph(3, [(0, 1, 2)])


def test_stubborn_out_of_range_raises():
    with pytest.raises(ValueError):
        Graph(3, [(0, 1)], stubborn=[5])


# -- integer-type validation ------------------------------------------------

def test_non_integer_vertex_rejected():
    # 1.9 is in range but not an integer -> would silently truncate downstream
    with pytest.raises(ValueError):
        Graph(3, [(0, 1.9)])


def test_integer_valued_float_is_coerced():
    g = Graph(3, [(0.0, 1.0)])          # integer-valued floats accepted
    assert g.edges == ((0, 1),)
    assert all(isinstance(x, int) for e in g.edges for x in e)


def test_float_n_vertices_rejected():
    with pytest.raises(ValueError):
        Graph(2.5, [])


def test_integer_valued_float_n_vertices_ok():
    g = Graph(3.0, [(0, 1)])
    assert g.n_vertices == 3 and isinstance(g.n_vertices, int)


def test_bool_rejected_as_vertex_and_count():
    with pytest.raises(ValueError):
        Graph(3, [(0, 1)], stubborn=[True])
    with pytest.raises(ValueError):
        Graph(True, [])


def test_query_methods_reject_out_of_range():
    g = Graph(3, [(0, 1)])
    for bad in (5, -1):
        with pytest.raises(ValueError):
            g.degree(bad)
        with pytest.raises(ValueError):
            g.neighbors(bad)
        with pytest.raises(ValueError):
            g.is_free(bad)
        with pytest.raises(ValueError):
            g.is_stubborn(bad)


# -- sources / targets / adjacency -----------------------------------------

def test_sources_and_targets():
    g = Graph(3, [(0, 1), (2, 1)])
    assert g.sources == (0, 2)
    assert g.targets == (1, 1)


def test_neighbors_ignore_orientation():
    g = Graph(3, [(0, 1), (2, 1)])
    assert g.neighbors(1) == [0, 2]
    assert g.neighbors(0) == [1]


def test_degree():
    g = Graph(3, [(0, 1), (2, 1)])
    assert g.degree(1) == 2
    assert g.degree(0) == 1
    assert g.degree(2) == 1


def test_incident_edges():
    g = Graph(4, [(0, 1), (2, 1), (0, 2)])
    assert g.incident_edges(0) == (0, 2)        # edge indices, either orientation
    assert g.incident_edges(1) == (0, 1)
    assert g.incident_edges(2) == (1, 2)
    assert g.incident_edges(3) == ()            # isolated
    # degree is exactly how many there are
    assert all(g.degree(v) == len(g.incident_edges(v)) for v in range(4))


def test_incident_edges_partition_by_endpoint():
    # every edge is incident to exactly its two endpoints, so the incidence lists
    # cover each edge index twice
    g = Graph.complete(4)
    seen = [e for v in range(4) for e in g.incident_edges(v)]
    assert sorted(seen) == sorted(list(range(g.n_edges)) * 2)


def test_incident_edges_validates_vertex():
    g = Graph.complete(3)
    with pytest.raises(ValueError):
        g.incident_edges(3)


# -- free / stubborn --------------------------------------------------------

def test_default_all_free():
    g = Graph(3, [(0, 1), (1, 2)])
    assert g.free_vertices == (0, 1, 2)
    assert g.stubborn_vertices == ()
    assert all(g.is_free(v) for v in range(3))
    assert not any(g.is_stubborn(v) for v in range(3))


def test_stubborn_partition():
    g = Graph(4, [(0, 1), (1, 2), (2, 3)], stubborn=[0, 3])
    assert g.stubborn_vertices == (0, 3)
    assert g.free_vertices == (1, 2)
    assert g.is_stubborn(0) and g.is_stubborn(3)
    assert g.is_free(1) and g.is_free(2)


def test_with_stubborn_does_not_mutate_base():
    g = Graph(3, [(0, 1), (1, 2)])
    g2 = g.with_stubborn([1])
    assert g.stubborn == frozenset()          # base unchanged
    assert g2.stubborn == frozenset({1})
    assert g2.edges == g.edges                 # structure preserved


# -- torch bridges ----------------------------------------------------------

def test_edge_index():
    g = Graph(3, [(0, 1), (2, 1)])
    ei = g.edge_index()
    assert ei.shape == (2, 2)
    assert ei.dtype == torch.long
    assert ei[0].tolist() == [0, 2]           # sources
    assert ei[1].tolist() == [1, 1]           # targets


def test_edge_index_empty():
    g = Graph(3, [])
    ei = g.edge_index()
    assert ei.shape == (2, 0)
    assert ei.dtype == torch.long


def test_masks():
    g = Graph(4, [(0, 1), (1, 2), (2, 3)], stubborn=[0, 3])
    free = g.free_mask()
    stub = g.stubborn_mask()
    assert free.dtype == torch.bool and free.shape == (4,)
    assert free.tolist() == [False, True, True, False]
    assert stub.tolist() == [True, False, False, True]
    assert torch.equal(stub, ~free)           # exact complement


def test_default_masks_all_free():
    g = Graph(3, [(0, 1)])
    assert g.free_mask().all().item() is True
    assert (~g.stubborn_mask()).all().item() is True


# -- standard constructors (analytical checks) ------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_complete_edge_count_and_orientation(n):
    g = Graph.complete(n)
    assert g.n_edges == n * (n - 1) // 2       # K_n edge count
    assert all(u < v for u, v in g.edges)      # oriented i -> j, i < j
    assert all(g.degree(v) == n - 1 for v in range(n))


def test_path():
    g = Graph.path(4)
    assert g.n_edges == 3
    assert g.edges == ((0, 1), (1, 2), (2, 3))
    assert g.degree(0) == 1 and g.degree(1) == 2


def test_cycle():
    g = Graph.cycle(4)
    assert g.n_edges == 4
    assert (3, 0) in g.edges                    # wraps around
    assert all(g.degree(v) == 2 for v in range(4))


def test_cycle_requires_three_vertices():
    with pytest.raises(ValueError):
        Graph.cycle(2)


def test_grid_structure():
    g = Graph.grid(2, 3)
    assert g.n_vertices == 6
    # horizontal: rows*(cols-1) = 2*2 = 4;  vertical: (rows-1)*cols = 1*3 = 3
    assert g.n_edges == 4 + 3
    # row-major labels: vertex 1 = (0,1) neighbors (0,0),(0,2),(1,1)
    assert g.neighbors(1) == [0, 2, 4]
    # corner (0,0)=0 has degree 2; interior-ish (0,1)=1 has degree 3
    assert g.degree(0) == 2
    assert g.degree(1) == 3


def test_complete_bipartite_structure():
    g = Graph.complete_bipartite(2, 3)
    assert g.n_vertices == 5 and g.n_edges == 6
    # left-major, oriented left -> right, right block labelled last
    assert g.edges == ((0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4))
    assert g.sources == (0, 0, 0, 1, 1, 1)
    # every left vertex sees every right vertex and no other left vertex
    assert g.neighbors(0) == [2, 3, 4]
    assert g.neighbors(2) == [0, 1]
    # edges out of left vertex i are the contiguous block [i*n_right, (i+1)*n_right)
    assert g.incident_edges(0) == (0, 1, 2)
    assert g.incident_edges(1) == (3, 4, 5)
    # ... and a right vertex touches one edge per left vertex, strided
    assert g.incident_edges(2) == (0, 3)


def test_complete_bipartite_one_left_is_the_star():
    """K_{1,n} is the star: the single left vertex joined to all n others."""
    g = Graph.complete_bipartite(1, 4)
    assert g.edges == ((0, 1), (0, 2), (0, 3), (0, 4))
    assert g.degree(0) == 4
    assert all(g.degree(v) == 1 for v in range(1, 5))


@pytest.mark.parametrize("n_left, n_right", [(1, 1), (1, 4), (3, 2), (4, 4), (2, 7)])
def test_complete_bipartite_properties(n_left, n_right):
    """The defining properties at several shapes, rather than one worked instance.

    Each is a way K_{m,n} could be built wrong: the wrong edge count, an edge inside
    a block, a mis-oriented edge, a lopsided degree, or a pair joined twice.
    """
    g = Graph.complete_bipartite(n_left, n_right)
    left, right = set(range(n_left)), set(range(n_left, n_left + n_right))

    assert g.n_vertices == n_left + n_right
    assert g.n_edges == n_left * n_right
    # bipartite AND oriented left -> right: every edge leaves `left`, lands in `right`
    assert all(u in left and v in right for u, v in g.edges)
    # complete: each side's degree is the size of the OTHER side
    assert all(g.degree(v) == n_right for v in left)
    assert all(g.degree(v) == n_left for v in right)
    # simple: n_left * n_right distinct unordered pairs, so no pair is joined twice
    assert len({frozenset(e) for e in g.edges}) == n_left * n_right


def test_complete_bipartite_validation():
    for bad in (0, -1, 2.5, True, None):
        with pytest.raises(ValueError):
            Graph.complete_bipartite(bad, 3)
        with pytest.raises(ValueError):
            Graph.complete_bipartite(3, bad)


def test_complete_bipartite_validation_is_not_decoration():
    """Unlike its siblings, this constructor NEEDS its own size check: a zero block
    still leaves n_vertices > 0, so without it K_{0,5} would quietly be five
    isolated vertices instead of an error."""
    assert [(i, j) for i in range(0) for j in range(5)] == []      # what it would build
    with pytest.raises(ValueError):
        Graph.complete_bipartite(0, 5)
    with pytest.raises(ValueError):                                # sibling, for contrast:
        Graph.complete(0)                                          # n_vertices <= 0 anyway


def test_constructors_accept_stubborn():
    g = Graph.path(3, stubborn=[0, 2])
    assert g.stubborn_vertices == (0, 2)
    assert g.free_vertices == (1,)

    b = Graph.complete_bipartite(2, 3, stubborn=[0, 3])
    assert b.stubborn_vertices == (0, 3)
    assert b.free_vertices == (1, 2, 4)


def test_repr():
    g = Graph.complete(4, stubborn=[0])
    r = repr(g)
    assert "n_vertices=4" in r and "n_edges=6" in r and "n_stubborn=1" in r
