#!/usr/bin/env python3
"""
Inspect a thresholded Add Health empirical graph for SIS analyses.

This script loads an Add Health community graph from the graph-tool
Netzschleuder collection, converts directed scored ties into an undirected
simple graph for one or more score thresholds, extracts the largest connected
component, and prints graph diagnostics relevant to the AME/Langevin SIS
workflow.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np


DEFAULT_NETWORK = "add_health/comm15"
DEFAULT_SCORE_PROPERTY = "activities"
DEFAULT_THRESHOLDS = (2, 3)


@dataclass(frozen=True)
class SimpleGraph:
    """Undirected simple graph represented by vertex count and edge pairs."""

    n_vertices: int
    edges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class GraphDiagnostics:
    """Summary diagnostics for an undirected simple graph."""

    n_vertices: int
    n_edges: int
    degree_min: int
    degree_mean: float
    degree_max: int
    total_wedges: int
    triangles: int
    transitivity: float
    average_local_clustering_all_nodes: float
    average_local_clustering_degree_ge_2: float
    average_edge_multiplicity: float
    fraction_edges_in_triangles: float
    max_edge_multiplicity: int


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the inspection script."""

    parser = argparse.ArgumentParser(
        description="Inspect thresholded Add Health empirical graphs for SIS runs."
    )
    parser.add_argument(
        "--network",
        default=DEFAULT_NETWORK,
        help=f"graph-tool collection network name, default: {DEFAULT_NETWORK}",
    )
    parser.add_argument(
        "--score-property",
        default=DEFAULT_SCORE_PROPERTY,
        help=f"edge property used for thresholding, default: {DEFAULT_SCORE_PROPERTY}",
    )
    parser.add_argument(
        "--thresholds",
        type=int,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="one or more integer score thresholds to inspect",
    )
    return parser.parse_args()


def load_graph_tool_network(network_name: str):
    """Load a graph-tool collection network and provide a clear failure message."""

    try:
        import graph_tool.all as gt
    except ImportError as exc:
        raise RuntimeError(
            "graph-tool is not available in this Python environment."
        ) from exc

    try:
        return gt.collection.ns[network_name]
    except KeyError as exc:
        raise RuntimeError(
            f"Could not load graph-tool collection network {network_name!r}. "
            "If this tries to fetch from Netzschleuder, make sure the graph is "
            "available in the local graph-tool cache or that network access is enabled."
        ) from exc


def graph_tool_property_keys(property_container: object) -> tuple[str, ...]:
    """Return graph-tool property keys as a sorted tuple of strings."""

    return tuple(sorted(str(key) for key in property_container.keys()))


def edge_score(edge_property, edge) -> float:
    """Return the numeric score stored on one graph-tool edge."""

    value = edge_property[edge]
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"Expected scalar edge score, found array value {value!r}")
        return float(value.item())
    return float(value)


def threshold_directed_graph_to_simple_edges(
    graph,
    *,
    score_property_name: str,
    threshold: int,
) -> tuple[tuple[int, int], ...]:
    """Convert directed scored ties to undirected unweighted simple edges."""

    if score_property_name not in graph.ep:
        available = ", ".join(graph_tool_property_keys(graph.ep))
        raise KeyError(
            f"Missing edge score property {score_property_name!r}. "
            f"Available edge properties: {available}"
        )

    score_property = graph.ep[score_property_name]
    edge_set: set[tuple[int, int]] = set()

    for edge in graph.edges():
        source = int(edge.source())
        target = int(edge.target())
        if source == target:
            continue
        if edge_score(score_property, edge) < threshold:
            continue

        u, v = sorted((source, target))
        edge_set.add((u, v))

    return tuple(sorted(edge_set))


def build_adjacency(
    n_vertices: int, edges: Iterable[tuple[int, int]]
) -> list[set[int]]:
    """Build adjacency sets for an undirected simple graph."""

    adjacency = [set() for _ in range(n_vertices)]
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def connected_components(adjacency: list[set[int]]) -> list[list[int]]:
    """Compute connected components from adjacency sets."""

    seen = np.zeros(len(adjacency), dtype=bool)
    components: list[list[int]] = []

    for start in range(len(adjacency)):
        if seen[start]:
            continue

        component: list[int] = []
        queue: deque[int] = deque([start])
        seen[start] = True

        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in adjacency[node]:
                if not seen[neighbor]:
                    seen[neighbor] = True
                    queue.append(neighbor)

        components.append(component)

    return components


def largest_connected_component(graph: SimpleGraph) -> SimpleGraph:
    """Extract and relabel the largest connected component."""

    adjacency = build_adjacency(graph.n_vertices, graph.edges)
    components = connected_components(adjacency)
    largest = max(components, key=len)
    largest_set = set(largest)
    relabel = {old: new for new, old in enumerate(sorted(largest))}

    lcc_edges = []
    for u, v in graph.edges:
        if u in largest_set and v in largest_set:
            lcc_edges.append((relabel[u], relabel[v]))

    return SimpleGraph(
        n_vertices=len(largest),
        edges=tuple(sorted(lcc_edges)),
    )


def graph_diagnostics(graph: SimpleGraph) -> GraphDiagnostics:
    """Compute degree, triangle, clustering, and edge-multiplicity diagnostics."""

    adjacency = build_adjacency(graph.n_vertices, graph.edges)
    degree = np.array([len(neighbors) for neighbors in adjacency], dtype=int)

    n_edges = len(graph.edges)
    total_wedges = int(np.sum(degree * (degree - 1) // 2))

    local_triangle_counts = np.zeros(graph.n_vertices, dtype=int)
    edge_multiplicities = []

    for u, v in graph.edges:
        common_neighbors = adjacency[u].intersection(adjacency[v])
        multiplicity = len(common_neighbors)
        edge_multiplicities.append(multiplicity)
        local_triangle_counts[u] += multiplicity
        local_triangle_counts[v] += multiplicity
        for w in common_neighbors:
            local_triangle_counts[w] += 1

    triangles = int(sum(edge_multiplicities) // 3)

    local_clustering = np.zeros(graph.n_vertices, dtype=float)
    degree_ge_2 = degree >= 2
    local_clustering[degree_ge_2] = (
        local_triangle_counts[degree_ge_2]
        / (degree[degree_ge_2] * (degree[degree_ge_2] - 1) / 2.0)
    )

    edge_multiplicities_array = np.array(edge_multiplicities, dtype=int)
    if n_edges == 0:
        average_edge_multiplicity = 0.0
        fraction_edges_in_triangles = 0.0
        max_edge_multiplicity = 0
    else:
        average_edge_multiplicity = float(np.mean(edge_multiplicities_array))
        fraction_edges_in_triangles = float(np.mean(edge_multiplicities_array > 0))
        max_edge_multiplicity = int(np.max(edge_multiplicities_array))

    if graph.n_vertices == 0:
        degree_min = 0
        degree_mean = 0.0
        degree_max = 0
        average_local_clustering_all_nodes = 0.0
    else:
        degree_min = int(np.min(degree))
        degree_mean = float(np.mean(degree))
        degree_max = int(np.max(degree))
        average_local_clustering_all_nodes = float(np.mean(local_clustering))

    if np.any(degree_ge_2):
        average_local_clustering_degree_ge_2 = float(
            np.mean(local_clustering[degree_ge_2])
        )
    else:
        average_local_clustering_degree_ge_2 = 0.0

    transitivity = 0.0 if total_wedges == 0 else 3.0 * triangles / total_wedges

    return GraphDiagnostics(
        n_vertices=graph.n_vertices,
        n_edges=n_edges,
        degree_min=degree_min,
        degree_mean=degree_mean,
        degree_max=degree_max,
        total_wedges=total_wedges,
        triangles=triangles,
        transitivity=float(transitivity),
        average_local_clustering_all_nodes=average_local_clustering_all_nodes,
        average_local_clustering_degree_ge_2=average_local_clustering_degree_ge_2,
        average_edge_multiplicity=average_edge_multiplicity,
        fraction_edges_in_triangles=fraction_edges_in_triangles,
        max_edge_multiplicity=max_edge_multiplicity,
    )


def print_diagnostics(
    *,
    threshold: int,
    full_graph: SimpleGraph,
    lcc_graph: SimpleGraph,
) -> None:
    """Print diagnostics for one threshold before and after GCC extraction."""

    diagnostics = graph_diagnostics(lcc_graph)
    gcc_fraction = (
        0.0 if full_graph.n_vertices == 0 else lcc_graph.n_vertices / full_graph.n_vertices
    )

    print()
    print(f"[threshold >= {threshold}]")
    print(f"N before GCC: {full_graph.n_vertices}")
    print(f"E before GCC: {len(full_graph.edges)}")
    print(f"N in GCC: {diagnostics.n_vertices}")
    print(f"E in GCC: {diagnostics.n_edges}")
    print(f"GCC fraction: {gcc_fraction:.6g}")
    print(
        "degree min/mean/max: "
        f"{diagnostics.degree_min} / "
        f"{diagnostics.degree_mean:.6g} / "
        f"{diagnostics.degree_max}"
    )
    print(f"total wedges: {diagnostics.total_wedges}")
    print(f"triangles: {diagnostics.triangles}")
    print(f"transitivity: {diagnostics.transitivity:.6g}")
    print(
        "avg local clustering (all nodes): "
        f"{diagnostics.average_local_clustering_all_nodes:.6g}"
    )
    print(
        "avg local clustering (degree >= 2): "
        f"{diagnostics.average_local_clustering_degree_ge_2:.6g}"
    )
    print(f"avg edge multiplicity: {diagnostics.average_edge_multiplicity:.6g}")
    print(f"fraction edges in triangles: {diagnostics.fraction_edges_in_triangles:.6g}")
    print(f"max edge multiplicity: {diagnostics.max_edge_multiplicity}")


def main() -> None:
    """Load Add Health data and inspect the requested thresholds."""

    args = parse_args()
    graph = load_graph_tool_network(args.network)

    print(f"Loaded graph-tool network: {args.network}")
    print(f"directed: {graph.is_directed()}")
    print(f"N raw: {graph.num_vertices()}")
    print(f"E raw: {graph.num_edges()}")
    print(f"g.vp.keys(): {graph_tool_property_keys(graph.vp)}")
    print(f"g.ep.keys(): {graph_tool_property_keys(graph.ep)}")

    for threshold in args.thresholds:
        edges = threshold_directed_graph_to_simple_edges(
            graph,
            score_property_name=args.score_property,
            threshold=threshold,
        )
        full_graph = SimpleGraph(
            n_vertices=int(graph.num_vertices()),
            edges=edges,
        )
        lcc_graph = largest_connected_component(full_graph)
        print_diagnostics(
            threshold=threshold,
            full_graph=full_graph,
            lcc_graph=lcc_graph,
        )


if __name__ == "__main__":
    main()
