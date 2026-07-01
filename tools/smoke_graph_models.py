#!/usr/bin/env python3
"""
Smoke tests for graph generators in graph_undirected.py.

The checks focus on structural invariants expected by the simulation runner:
each undirected edge is stored once with v1 < v2, edges are lexicographically
sorted, and generated graphs have the requested degree properties.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "undirectedGC" / "sim" / "run"
sys.path.insert(0, str(RUN_DIR))

from graph_undirected import (
    generate_undirected_k_regular_graph,
    generate_undirected_power_law_graph,
    truncated_power_law_sampler,
)


def assert_sorted_simple_edge_arrays(
    label: str, v1: np.ndarray, v2: np.ndarray
) -> None:
    if v1.shape != v2.shape:
        raise AssertionError(f"{label}: v1 and v2 shapes differ")
    if np.any(v1 >= v2):
        raise AssertionError(f"{label}: expected every stored edge to have v1 < v2")

    edges = list(zip(v1.tolist(), v2.tolist()))
    if len(edges) != len(set(edges)):
        raise AssertionError(f"{label}: duplicate undirected edges found")

    if len(v1) > 1:
        order = np.lexsort((v2, v1))
        if not np.array_equal(order, np.arange(len(v1))):
            raise AssertionError(f"{label}: edges are not lexicographically sorted")


def assert_k_regular_graph(N_vertices: int, degree: int) -> None:
    v1, v2 = generate_undirected_k_regular_graph(N_vertices, degree)

    assert_sorted_simple_edge_arrays("k_regular", v1, v2)

    expected_edges = N_vertices * degree // 2
    if len(v1) != expected_edges:
        raise AssertionError(
            f"k_regular: expected {expected_edges} edges, got {len(v1)}"
        )

    degrees = np.zeros(N_vertices, dtype=np.int64)
    np.add.at(degrees, v1, 1)
    np.add.at(degrees, v2, 1)

    if not np.all(degrees == degree):
        raise AssertionError(
            f"k_regular: expected all degrees to be {degree}, got {degrees}"
        )


def assert_power_law_sampler_support(
    exponent: float, kmin: int, kmax: int, n_samples: int = 1000
) -> None:
    sample_k = truncated_power_law_sampler(exponent=exponent, kmin=kmin, kmax=kmax)
    samples = np.array([sample_k() for _ in range(n_samples)], dtype=np.int64)

    if np.any(samples < kmin) or np.any(samples > kmax):
        raise AssertionError(
            f"power_law sampler: samples outside [{kmin}, {kmax}]: {samples}"
        )

    if len(np.unique(samples)) < 2:
        raise AssertionError(
            "power_law sampler: expected more than one sampled degree value"
        )


def assert_power_law_graph(
    N_vertices: int, exponent: float, kmin: int, kmax: int
) -> None:
    v1, v2 = generate_undirected_power_law_graph(
        N_vertices=N_vertices, exponent=exponent, kmin=kmin, kmax=kmax
    )

    assert_sorted_simple_edge_arrays("power_law", v1, v2)

    if len(v1) == 0:
        raise AssertionError("power_law: expected at least one edge")

    degrees = np.zeros(N_vertices, dtype=np.int64)
    np.add.at(degrees, v1, 1)
    np.add.at(degrees, v2, 1)

    if degrees.max() > kmax:
        raise AssertionError(
            f"power_law: expected max degree <= {kmax}, got {degrees.max()}"
        )
    if degrees.min() < 0:
        raise AssertionError(
            f"power_law: expected non-negative degrees, got {degrees}"
        )


def assert_raises_value_error(label: str, func) -> None:
    try:
        func()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError")


def main() -> None:
    np.random.seed(1)

    assert_k_regular_graph(N_vertices=20, degree=4)
    assert_k_regular_graph(N_vertices=2, degree=1)
    assert_k_regular_graph(N_vertices=10, degree=0)

    assert_raises_value_error(
        "negative degree",
        lambda: generate_undirected_k_regular_graph(N_vertices=10, degree=-1),
    )
    assert_raises_value_error(
        "degree too large",
        lambda: generate_undirected_k_regular_graph(N_vertices=10, degree=10),
    )
    assert_raises_value_error(
        "odd degree sum",
        lambda: generate_undirected_k_regular_graph(N_vertices=9, degree=3),
    )

    assert_power_law_sampler_support(exponent=2.5, kmin=2, kmax=8)
    assert_power_law_graph(N_vertices=50, exponent=2.5, kmin=2, kmax=8)

    assert_raises_value_error(
        "power_law kmin too small",
        lambda: generate_undirected_power_law_graph(
            N_vertices=50, exponent=2.5, kmin=0, kmax=8
        ),
    )
    assert_raises_value_error(
        "power_law invalid support",
        lambda: generate_undirected_power_law_graph(
            N_vertices=50, exponent=2.5, kmin=8, kmax=2
        ),
    )
    assert_raises_value_error(
        "power_law invalid exponent",
        lambda: generate_undirected_power_law_graph(
            N_vertices=50, exponent=0.0, kmin=2, kmax=8
        ),
    )
    assert_raises_value_error(
        "power_law kmax too large",
        lambda: generate_undirected_power_law_graph(
            N_vertices=8, exponent=2.5, kmin=2, kmax=8
        ),
    )

    print("[ok] graph model smoke tests passed")


if __name__ == "__main__":
    main()
