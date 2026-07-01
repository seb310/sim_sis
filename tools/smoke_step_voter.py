#!/usr/bin/env python3
"""
Smoke test for one node-voter edge event in step_undirected.py.

A two-node graph starts in a discordant state. The single edge is scheduled to
fire under node-voter dynamics, and the test checks that one endpoint copies the
other, producing consensus while keeping counts, edge types, infected-neighbour
counts, and Skm/Ikm tables consistent.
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
from step_undirected import (
    CONTACT_RULE_NODE_VOTER,
    EDGE_RATE_RULE_NODE_VOTER,
    find_edge_types,
    prep_rates,
    step,
)


def assert_array_equal(label: str, actual: ArrayLike, expected: ArrayLike) -> None:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    if not np.array_equal(actual_arr, expected_arr):
        raise AssertionError(f"{label}: expected {expected_arr}, got {actual_arr}")


def main() -> None:
    np.random.seed(1)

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

    # Initital state: vertex 0 in state 0, vertex 1 in state 1.
    vertex_states = np.array([0, 1], dtype=int)
    not_vertex_states = ~vertex_states

    voter_rate = 1.0
    edge_rates = np.array([-1.0, voter_rate, -1.0])
    allowed_edges, inv_edge_rates = prep_rates(edge_rates)

    # No vertex events.
    vertex_rates = np.array([-1.0, -1.0])
    allowed_vertices, inv_vertex_rates = prep_rates(vertex_rates)

    edge_types = find_edge_types(v1_sorted, v2_sorted_by_v1, vertex_states, n_states)

    m = np.zeros(N_vertices, dtype=np.int64)
    np.add.at(m, v1_sorted, vertex_states[v2_sorted_by_v1])
    np.add.at(m, v2_sorted_by_v1, vertex_states[v1_sorted])

    # Initial km counts: state-0 vertex has degree 1 and one state-1 neighbour;
    # state-1 vertex has degree 1 and zero state-1 neighbours.
    Skm_current = np.zeros((2, 2), dtype=np.int32)
    Ikm_current = np.zeros((2, 2), dtype=np.int32)
    Skm_current[1, 1] = 1
    Ikm_current[1, 0] = 1

    # Initial counts of vertices in each state (S, I).
    current_counts = np.bincount(vertex_states, minlength=n_states)

    # Set edge event to occur at t=0.25. Both vertex events disabled
    events = np.array(
        [
            [0.0, 0.25],  # Edge event
            [1.0, np.inf],  # Vertex 0 event (disabled)
            [2.0, np.inf],  # Vertex 1 event (disabled)
        ],
        dtype=np.float64,
    )

    # Call step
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
        0.0,  # current_time
        current_counts,
        Skm_current,
        Ikm_current,
        edge_rate_rule=EDGE_RATE_RULE_NODE_VOTER,
        contact_rule=CONTACT_RULE_NODE_VOTER,
        voter_rate=voter_rate,
    )

    # Assert event happened
    if check != 1:
        raise AssertionError(f"Expected check=1, got {check}")
    if current_time != 0.25:
        raise AssertionError(f"Expected current_time=0.25, got {current_time}")

    # Assert consensus
    if not np.all(vertex_states == vertex_states[0]):
        raise AssertionError(f"Expected consensus, got vertex_states={vertex_states}")

    # Assert counts
    final_state = int(vertex_states[0])

    if final_state == 0:
        assert_array_equal("vertex_states", vertex_states, [0, 0])
        assert_array_equal("current_counts", current_counts, [2, 0])
        assert_array_equal("m", m, [0, 0])
        assert_array_equal("edge_types", edge_types, [0])

        # Assert Skm and Ikm counts
        if Ikm_current.sum() != 0:
            raise AssertionError(
                f"Expected no state-1 km counts, got {Ikm_current.sum()}"
            )
        if Skm_current.sum() != 2:
            raise AssertionError(
                f"Expected 2 state-0 km counts, got {Skm_current.sum()}"
            )
        if Skm_current[1, 0] != 2:
            raise AssertionError(f"Expected Skm[1, 0] = 2, got {Skm_current[1, 0]}")

    elif final_state == 1:
        assert_array_equal("vertex_states", vertex_states, [1, 1])
        assert_array_equal("current_counts", current_counts, [0, 2])
        assert_array_equal("m", m, [1, 1])
        assert_array_equal("edge_types", edge_types, [2])

        # Assert Skm and Ikm counts
        if Skm_current.sum() != 0:
            raise AssertionError(
                f"Expected no state-0 km counts, got {Skm_current.sum()}"
            )
        if Ikm_current.sum() != 2:
            raise AssertionError(
                f"Expected 2 state-1 km counts, got {Ikm_current.sum()}"
            )
        if Ikm_current[1, 1] != 2:
            raise AssertionError(f"Expected Ikm[1, 1] = 2, got {Ikm_current[1, 1]}")

    else:
        raise AssertionError(f"Unexpected final state: {final_state}")

    print("[ok] node-voter step smoke test passed")


if __name__ == "__main__":
    main()
