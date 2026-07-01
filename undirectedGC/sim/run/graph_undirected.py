"""
Utilities for generating and indexing undirected random graphs.

Graphs are represented by two parallel edge arrays, ``v1`` and ``v2``, where
each undirected edge is stored once with ``v1[i] < v2[i]``. The primary edge
ordering is lexicographic by ``(v1, v2)``; helper functions construct the
corresponding ordering by ``v2`` and pointer arrays for efficient traversal of
the two endpoint orientations.

The module also provides random graph generators used by the simulation
runners, plus a helper for extracting and relabeling the largest connected
component before simulation.
"""

import numpy as np
import graph_tool.all as gt
from collections import Counter
from collections.abc import Callable


def generate_undirected_ER_graph(
    N_vertices: int, p_edges: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate an undirected Erdős-Rényi graph.

    Each possible undirected edge appears independently with probability
    ``p_edges``. Edges are returned once, oriented so that
    ``v1_sorted[i] < v2_sorted_by_v1[i]``, and sorted lexicographically by
    ``(v1_sorted, v2_sorted_by_v1)``.

    Parameters
    ----------
    N_vertices : int
        Number of vertices in the graph.
    p_edges : float
        Probability of an edge existing between any two vertices.

    Returns
    -------
    v1_sorted : np.ndarray
        Array of vertex indices for the first vertex of each edge, sorted in
        ascending order.
    v2_sorted_by_v1 : np.ndarray
        Array of vertex indices for the second vertex of each edge,
        corresponding to v1_sorted.
    """
    # Step 1: generate all possible edges (upper triangular, i < j)
    possible_v1, possible_v2 = np.triu_indices(N_vertices, k=1)

    # Step 2: randomly decide which edges exist
    mask = np.random.rand(len(possible_v1)) < p_edges
    v1 = possible_v1[mask]
    v2 = possible_v2[mask]

    # Step 3: sort edges lexicographically by v1, then v2>v1
    order = np.lexsort(
        (v2, v1)
    )  # they should technically already be sorted like this, this is defensive
    v1_sorted = v1[order]
    v2_sorted_by_v1 = v2[order]

    return v1_sorted, v2_sorted_by_v1


#################


def take_largest_connected_component(
    N_vertices_full: int, v1: np.ndarray, v2: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Extract the largest connected component from an undirected graph.

    The input graph is defined by parallel edge arrays ``v1`` and ``v2``. The
    returned graph contains only edges internal to the largest connected
    component, with vertices relabeled to ``0, ..., N_connected - 1``.

    Parameters
    ----------
    N_vertices_full : int
        Total number of vertices in the original graph.
    v1 : np.ndarray
        Array of vertex indices for the first vertex of each edge.
    v2 : np.ndarray
        Array of vertex indices for the second vertex of each edge.

    Returns
    -------
    N_connected : int
        Number of vertices in the largest connected component.
    v1_new : np.ndarray
        Array of vertex indices for the first vertex of each edge in the LCC,
        relabeled to [0, N_connected-1].
    v2_new : np.ndarray
        Array of vertex indices for the second vertex of each edge in the LCC,
        relabeled to [0, N_connected-1].
    """

    # Build undirected graph
    g = gt.Graph(directed=False)
    g.add_vertex(N_vertices_full)

    edges = np.vstack((v1, v2)).T
    g.add_edge_list(edges)

    # Connected components (no need for directed=False anymore)
    comp, hist = gt.label_components(g)
    largest_comp = np.argmax(hist)

    # Boolean mask of vertices in LCC
    mask_vertices = comp.a == largest_comp
    N_connected = int(mask_vertices.sum())

    if N_connected == 0:
        return 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    # Relabel nodes
    old_to_new = -np.ones(N_vertices_full, dtype=np.int32)
    old_to_new[mask_vertices] = np.arange(N_connected, dtype=np.int32)

    # Keep only edges inside LCC
    mask_edges = mask_vertices[v1] & mask_vertices[v2]

    v1_new = old_to_new[v1[mask_edges]]
    v2_new = old_to_new[v2[mask_edges]]

    return N_connected, v1_new, v2_new


def v1_pointer(v1_sorted: np.ndarray, N_vertices: int) -> np.ndarray:
    """
    Create a pointer array for edges grouped by their first endpoint.

    For an edge representation where each undirected edge is stored once as
    ``v1 < v2``, this pointer indexes the slice of ``v2_sorted_by_v1``
    containing neighbours for which a vertex appears as the first endpoint.

    Parameters
    ----------
    v1_sorted : np.ndarray
        Array of vertex indices for the first vertex of each edge, sorted in ascending order.
    N_vertices : int
        Total number of vertices in the graph.

    Returns
    -------
    ptr : np.ndarray
        Pointer array of length ``N_vertices + 1``. For vertex ``i``, the
        corresponding second endpoints are in
        ``v2_sorted_by_v1[ptr[i]:ptr[i + 1]]``.
    """
    counts = np.bincount(v1_sorted, minlength=N_vertices)

    ptr = np.zeros(N_vertices + 1, dtype=int)
    ptr[1:] = np.cumsum(counts)

    return ptr  # neighbors_of_i = v2_sorted_by_v1[ptr[i]:ptr[i+1]]


def sort_v1_by_v2(
    v1_sorted: np.ndarray, v2_sorted_by_v1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sort the edges of an undirected graph by the second vertex of each edge.
    This function takes the sorted arrays of the first and second vertices of
    each edge and returns new arrays sorted by the second vertex.

    Parameters
    ----------
    v1_sorted : np.ndarray
        Array of vertex indices for the first vertex of each edge, sorted in
        ascending order.
    v2_sorted_by_v1 : np.ndarray
        Array of vertex indices for the second vertex of each edge,
        corresponding to v1_sorted.

    Returns
    -------
    v1_sorted_by_v2 : np.ndarray
        Array of vertex indices for the first vertex of each edge, sorted by the
        second vertex.
    v2_sorted : np.ndarray
        Array of vertex indices for the second vertex of each edge, sorted in
        ascending order.
    edge_ids_sorted_by_v2 : np.ndarray
        Array of edge indices corresponding to the sorted edges, allowing for
        tracking of original edge positions.
    """
    E = len(v1_sorted)
    edge_ids = np.arange(E)

    idx = np.lexsort((v1_sorted, v2_sorted_by_v1))

    v1_sorted_by_v2 = v1_sorted[idx]
    v2_sorted = v2_sorted_by_v1[idx]
    edge_ids_sorted_by_v2 = edge_ids[idx]

    return v1_sorted_by_v2, v2_sorted, edge_ids_sorted_by_v2


def v2_pointer(v2_sorted: np.ndarray, N_vertices: int) -> np.ndarray:
    """
    Create a pointer array for edges grouped by their second endpoint.

    For an edge representation where each undirected edge is stored once as
    ``v1 < v2``, this pointer indexes the slice of ``v1_sorted_by_v2``
    containing neighbours for which a vertex appears as the second endpoint.

    Parameters
    ----------
    v2_sorted : np.ndarray
        Array of vertex indices for the second vertex of each edge, sorted in
        ascending order.
    N_vertices : int
        Total number of vertices in the graph.

    Returns
    -------
    ptr : np.ndarray
        Pointer array of length ``N_vertices + 1``. For vertex ``i``, the
        corresponding first endpoints are in
        ``v1_sorted_by_v2[ptr[i]:ptr[i + 1]]``.
    """
    counts = np.bincount(v2_sorted, minlength=N_vertices)

    ptr = np.zeros(N_vertices + 1, dtype=int)
    ptr[1:] = np.cumsum(counts)

    return ptr  # neighbors_of_i = v1_sorted_by_v2[ptr[i]:ptr[i+1]]


def _extract_edges_from_gt_graph(g: gt.Graph) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract graph-tool edges into the simulator's edge-array format.

    Parameters
    ----------
    g : gt.Graph
        A graph-tool Graph object representing the undirected graph.

    Returns
    -------
    v1 : np.ndarray
        First endpoint of each undirected edge after orienting edges so that
        ``v1[i] < v2[i]``. The edge arrays are sorted lexicographically by
        ``(v1, v2)``.
    v2 : np.ndarray
        Second endpoint of each undirected edge, corresponding to ``v1``.
    """
    edges = np.array(
        [(int(e.source()), int(e.target())) for e in g.edges()], dtype=np.int64
    )

    # Sort edges lexicographically by v1, then v2>v1
    if edges.size == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    v1 = np.minimum(edges[:, 0], edges[:, 1])
    v2 = np.maximum(edges[:, 0], edges[:, 1])

    order = np.lexsort((v2, v1))

    return v1[order], v2[order]


###################################################################


def truncated_poisson_sampler(
    lam: float = 5, kmin: int = 3, kmax: int = 20
) -> Callable[[], int]:
    """
    Create a sampler for a bounded discrete Poisson distribution.

    The returned callable samples integers from the Poisson distribution with
    parameter ``lam``, conditioned on ``kmin <= k <= kmax``.

    Parameters
    ----------
    lam : float
        Rate parameter of the underlying Poisson distribution. The mean of the
        truncated distribution is generally different from ``lam``.
    kmin : int
        The minimum value (inclusive) for the truncated Poisson distribution.
    kmax : int
        The maximum value (inclusive) for the truncated Poisson distribution.

    Returns
    -------
    sample_k : callable[[], int]
        A function that, when called, returns a random integer sampled from the
        truncated Poisson distribution defined by the specified parameters.
    """
    ks = np.arange(kmin, kmax + 1)  # (kmin, kmin+1, ..., kmax)

    log_fact = np.array(
        [np.sum(np.log(np.arange(1, k + 1))) if k > 1 else 0.0 for k in ks]
    )

    log_p = ks * np.log(lam) - lam - log_fact
    p = np.exp(log_p - log_p.max())
    p = p / p.sum()

    def sample_k():
        return int(np.random.choice(ks, p=p))

    return sample_k


def truncated_power_law_sampler(
    exponent: float = 1.0, kmin: int = 3, kmax: int = 20
) -> Callable[[], int]:
    """
    Create a sampler for a bounded discrete power-law distribution.

    The returned callable samples integer degrees ``k`` with probability
    proportional to ``k ** (-exponent)`` on the support
    ``kmin <= k <= kmax``.

    Parameters
    ----------
    exponent : float
        The exponent parameter of the power-law distribution.
    kmin : int
        The minimum value (inclusive) for the truncated power-law distribution.
    kmax : int
        The maximum value (inclusive) for the truncated power-law distribution.

    Returns
    -------
    sample_k : callable[[], int]
        A function that, when called, returns a random integer sampled from the
        truncated power-law distribution defined by the specified parameters.
    """
    # Array of possible degrees from kmin to kmax
    ks = np.arange(kmin, kmax + 1)  # (kmin, kmin+1, ..., kmax)

    log_p = -exponent * np.log(ks)
    p = np.exp(log_p - log_p.max())  # prevent underflow
    p = p / p.sum()

    def sample_k():
        return int(np.random.choice(ks, p=p))

    return sample_k


def generate_undirected_poisson_graph(
    N_vertices: int, lam: float = 5, kmin: int = 3, kmax: int = 20, n_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple undirected configuration-model graph.

    Degrees are sampled from a bounded Poisson distribution. Self-loops and
    parallel edges are disallowed by ``graph_tool.random_graph``. Edges are
    returned once, oriented as ``v1 < v2``, and sorted lexicographically by
    ``(v1, v2)``.

    Parameters
    ----------
    N_vertices : int
        The number of vertices in the graph.
    lam : float
        The lambda parameter of the Poisson distribution (mean).
    kmin : int
        The minimum value (inclusive) for the truncated Poisson distribution.
    kmax : int
        The maximum value (inclusive) for the truncated Poisson distribution.
    n_iter : int
        The number of iterations for the configuration model.

    Returns
    -------
    v1 : np.ndarray
        First endpoint of each undirected edge after orienting edges so that
        ``v1[i] < v2[i]``. Edge arrays are sorted lexicographically by
        ``(v1, v2)``.
    v2 : np.ndarray
        Second endpoint of each undirected edge, corresponding to ``v1``.
    """
    sample_k = truncated_poisson_sampler(lam, kmin, kmax)  # sampler function

    # Generate a random graph using the configuration model with the specified parameters.
    g = gt.random_graph(
        N_vertices,
        sample_k,
        directed=False,
        model="configuration",
        self_loops=False,
        parallel_edges=False,
        n_iter=n_iter,
    )  # if sample_k is not graphical, it will call the sampler again?

    # Extract edges from the generated graph and return them as two sorted arrays.
    return _extract_edges_from_gt_graph(g)


def generate_undirected_k_regular_graph(
    N_vertices: int, degree: int, n_iter: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple undirected random regular graph.

    The graph is generated with the configuration model using a constant degree
    sampler. Self-loops and parallel edges are disallowed. Each returned edge
    is stored once as ``(v1[i], v2[i])`` with ``v1[i] < v2[i]``, and the arrays
    are sorted lexicographically by ``(v1, v2)``.

    Parameters
    ----------
    N_vertices : int
        Number of vertices in the graph.
    degree : int
        Degree of every vertex. Must satisfy ``0 <= degree < N_vertices`` and
        ``N_vertices * degree`` must be even.
    n_iter : int, optional
        Number of rewiring iterations used by ``graph_tool.random_graph``, by
        default 100.

    Returns
    -------
    v1 : np.ndarray
        First endpoint of each undirected edge, sorted lexicographically with
        ``v2``.
    v2 : np.ndarray
        Second endpoint of each undirected edge, corresponding to ``v1``.

    Raises
    ------
    ValueError
        If ``degree`` is outside the valid range for a simple graph, or if
        ``N_vertices * degree`` is odd.
    """
    # Graphability checks:
    # degree must be in the range [0, N_vertices)
    if degree < 0 or degree >= N_vertices:
        raise ValueError("degree must be in the range [0, N_vertices).")
    # N_vertices * degree must be even for a degree-regular graph
    if (N_vertices * degree) % 2 != 0:
        raise ValueError("N_vertices * degree must be even for a degree-regular graph.")

    # Degree sampler
    sample_degree = lambda: degree

    # Generate a random graph using the configuration model with the specified parameters.
    g = gt.random_graph(
        N_vertices,
        sample_degree,
        directed=False,
        model="configuration",
        self_loops=False,
        parallel_edges=False,
        n_iter=n_iter,
    )

    # Extract edges from the generated graph and return them as two sorted arrays.
    return _extract_edges_from_gt_graph(g)


def generate_undirected_power_law_graph(
    N_vertices: int,
    exponent: float = 1.0,
    kmin: int = 3,
    kmax: int = 20,
    n_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple undirected configuration-model graph.

    Degrees are sampled from a bounded power-law distribution. Self-loops and
    parallel edges are disallowed by ``graph_tool.random_graph``. Edges are
    returned once, oriented as ``v1 < v2``, and sorted lexicographically by
    ``(v1, v2)``.

    Parameters
    ----------
    N_vertices : int
        The number of vertices in the graph.
    exponent : float
        The exponent parameter of the power-law distribution.
    kmin : int
        The minimum value (inclusive) for the truncated power-law distribution.
    kmax : int
        The maximum value (inclusive) for the truncated power-law distribution.
    n_iter : int
        The number of iterations for the configuration model.

    Returns
    -------
    v1 : np.ndarray
        First endpoint of each undirected edge after orienting edges so that
        ``v1[i] < v2[i]``. Edge arrays are sorted lexicographically by
        ``(v1, v2)``.
    v2 : np.ndarray
        Second endpoint of each undirected edge, corresponding to ``v1``.

    Raises
    ------
    ValueError
        If the power-law support is invalid, if ``exponent <= 0``, or if
        ``kmax`` is too large for a simple graph on ``N_vertices`` vertices.
    """
    # Checks
    if kmin < 1:
        raise ValueError("kmin must be >= 1")
    if kmax < kmin:
        raise ValueError("kmax must be >= kmin")
    if exponent <= 0:
        raise ValueError("exponent must be > 0")
    if kmax >= N_vertices:
        raise ValueError("kmax must be less than N_vertices.")
    sample_k = truncated_power_law_sampler(exponent, kmin, kmax)  # sampler function

    # Generate a random graph using the configuration model with the specified parameters.
    g = gt.random_graph(
        N_vertices,
        sample_k,
        directed=False,
        model="configuration",
        self_loops=False,
        parallel_edges=False,
        n_iter=n_iter,
    )

    # Extract edges from the generated graph and return them as two sorted arrays.
    return _extract_edges_from_gt_graph(g)
