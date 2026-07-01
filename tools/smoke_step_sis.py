#!/usr/bin/env python3
"""
Smoke test for one SIS recovery event in step_undirected.py.

A two-node graph starts in state I-S, the infected vertex is scheduled to
recover, and the test checks that the engine updates states, counts,
infected-neighbour counts, and Skm/Ikm tables consistently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "undirectedGC" / "sim" / "run"
sys.path.insert(0, str(RUN_DIR))

from graph_undirected import sort_v1_by_v2, v1_pointer, v2_pointer
from step_undirected import find_edge_types, prep_rates, step


def assert_array_equal(label: str, actual: ArrayLike, expected: ArrayLike) -> None:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    if not np.array_equal(actual_arr, expected_arr):
        raise AssertionError(f"{label}: expected {expected_arr}, got {actual_arr}")


def main() -> None:
    # One undirected edge: 0 -- 1.
    v1_sorted = np.array([0], dtype=np.int64)
    v2_sorted_by_v1 = np.array([1], dtype=np.int64)
    v1_sorted_by_v2, v2_sorted, edge_ids_sorted_by_v2 = sort_v1_by_v2(
        v1_sorted, v2_sorted_by_v1
    )

    N_vertices = 2
    N_edges = 1
    n_states = 2

    ptr_v1 = v1_pointer(v1_sorted, N_vertices)
    ptr_v2 = v2_pointer(v2_sorted, N_vertices)
    deg = np.array([1, 1], dtype=np.int64)

    # Initial state: vertex 0 infected, vertex 1 susceptible.
    vertex_states = np.array([1, 0], dtype=int)
    not_vertex_states = ~vertex_states

    edge_rates = np.array([-1.0, 1.0, -1.0])
    allowed_edges, inv_edge_rates = prep_rates(edge_rates)
    vertex_rates = np.array([-1.0, 1.0])
    allowed_vertices, inv_vertex_rates = prep_rates(vertex_rates)

    edge_types = find_edge_types(v1_sorted, v2_sorted_by_v1, vertex_states, n_states)

    m = np.zeros(N_vertices, dtype=np.int64)
    np.add.at(m, v1_sorted, vertex_states[v2_sorted_by_v1])
    np.add.at(m, v2_sorted_by_v1, vertex_states[v1_sorted])

    Skm_current = np.zeros((2, 2), dtype=np.int32)
    Ikm_current = np.zeros((2, 2), dtype=np.int32)
    Skm_current[1, 1] = 1
    Ikm_current[1, 0] = 1

    current_counts = np.bincount(vertex_states, minlength=n_states)

    # Force vertex 0's recovery event to be the next event.
    events = np.array(
        [
            [0.0, np.inf],
            [1.0, 0.25],
            [2.0, np.inf],
        ],
        dtype=np.float64,
    )

    check, current_time, current_counts = step(
        N_edges,
        vertex_states,
        not_vertex_states,
        events,
        edge_types,
        allowed_edges,
        inv_edge_rates,
        allowed_vertices,
        inv_vertex_rates,
        v1_sorted,
        v2_sorted_by_v1,
        v1_sorted_by_v2,
        edge_ids_sorted_by_v2,
        ptr_v1,
        ptr_v2,
        deg,
        m,
        n_states,
        0.0,
        current_counts,
        Skm_current,
        Ikm_current,
    )

    if check != 1:
        raise AssertionError(f"expected check=1, got {check}")
    if current_time != 0.25:
        raise AssertionError(f"expected current_time=0.25, got {current_time}")

    assert_array_equal("vertex_states", vertex_states, [0, 0])
    assert_array_equal("current_counts", current_counts, [2, 0])
    assert_array_equal("m", m, [0, 0])
    assert_array_equal("edge_types", edge_types, [0])

    if Ikm_current.sum() != 0:
        raise AssertionError(f"expected no infected km mass, got {Ikm_current.sum()}")
    if Skm_current.sum() != 2:
        raise AssertionError(
            f"expected two susceptible km counts, got {Skm_current.sum()}"
        )
    if Skm_current[1, 0] != 2:
        raise AssertionError(f"expected Skm[1,0]=2, got {Skm_current[1, 0]}")

    print("[ok] SIS step smoke test passed")


if __name__ == "__main__":
    main()
