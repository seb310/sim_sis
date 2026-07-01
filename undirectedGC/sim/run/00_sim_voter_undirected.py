"""
Run node-update voter-model simulations on undirected random graphs.

The voter dynamics use one degree-weighted clock per discordant undirected edge:
an edge (u, v) with different endpoint states fires at rate
q * (1 / k_u + 1 / k_v), then one endpoint copies the other with probability
proportional to the inverse degree of the copying endpoint. There are no
spontaneous vertex events. Outputs are written under simulation_outputs/00_sim_voter.
"""

import multiprocessing
import time

import numpy as np

from run_paths import make_run_paths
from sim_unit_undirected import run_sim
from step_undirected import (
    CONTACT_RULE_NODE_VOTER,
    EDGE_RATE_RULE_NODE_VOTER,
    prep_rates,
)
from time_grid import make_time_grid


def value_output_label(value: float) -> str:
    text = f"{value:g}"
    if "." not in text:
        text = f"{value:.1f}"
    return text.replace(".", "p")


def voter_parameter_output_label(voter_rate: float) -> str:
    return f"voter_rate_{value_output_label(voter_rate)}"


def main() -> None:
    whole_start = time.perf_counter()

    # User-defined run parameters.
    model_name = "voter"

    n_instances = 1
    n_vertices_values = [30]
    initial_state_1_fraction = 0.5

    process_multiplier = 1
    chunk_size = 10
    num_workers = 2
    nice_level = 10
    save_full_process = True

    voter_rate = 1.0

    graph_model = "poisson"
    poisson_lam = 5
    poisson_kmin = 3
    poisson_kmax = 20
    poisson_n_iter = 100
    mean_degree_values = [poisson_lam]

    time_grid_safety = 7
    time_grid_fine_factor = 5

    # Derived voter-model parameters (state 0 and state 1 are opinions).
    paths = make_run_paths(__file__, model_name)
    fractions_initial = np.array([initial_state_1_fraction])
    n_states = 2
    n_edge_types = n_states * (n_states + 1) // 2

    edge_rate_rule = EDGE_RATE_RULE_NODE_VOTER
    contact_rule = CONTACT_RULE_NODE_VOTER

    # Edge type order for two states: 00, 01, 11. Only discordant edges
    # can produce opinion changes, so discordant edges must be allowed.
    # The actual node-voter edge rate is degree-weighted.
    edge_rates = np.array([-1.0, voter_rate, -1.0])
    allowed_edges, inv_edge_rates = prep_rates(edge_rates)

    if n_edge_types != len(edge_rates):
        print(
            f"Warning: n_edge_types = {n_edge_types} does not match "
            f"length of edge_rates = {len(edge_rates)}. Check parameters."
        )

    # Voter dynamics has no spontaneous vertex events.
    vertex_rates = np.array([-1.0, -1.0])
    allowed_vertices, inv_vertex_rates = prep_rates(vertex_rates)

    voter_dir = paths.base_outdir / voter_parameter_output_label(voter_rate)
    full_process_dir = voter_dir / "FullProcess"

    print(
        f"Running {model_name} simulations: {n_instances} instances, "
        f"{n_vertices_values} vertices, "
        f"voter_rate = {voter_rate}, "
        f"poisson_lam = {poisson_lam}, poisson_kmin = {poisson_kmin}, "
        f"poisson_kmax = {poisson_kmax}, "
        f"initial state-1 probability = {initial_state_1_fraction} "
        f"(multiplier = {process_multiplier} => "
        f"{process_multiplier * n_vertices_values[0]} processes per instance)\n"
        f"Output directory: {voter_dir}\n"
    )

    for n_vertices_full in n_vertices_values:
        for mean_degree in mean_degree_values:
            if mean_degree > n_vertices_full:
                continue

            p_edges = mean_degree / (n_vertices_full - 1)

            n_processes_per_instance = process_multiplier * n_vertices_full

            T_max, N_time_bins, time_grid = make_time_grid(
                n_vertices_full,
                mean_degree,
                lambda_rate=voter_rate,
                safety=time_grid_safety,
                fine_factor=time_grid_fine_factor,
            )

            stability_checker = [
                n_vertices_full * i for i in range(1, process_multiplier + 1)
            ]

            spec_outdir = voter_dir / f"N{n_vertices_full}_k{mean_degree}"

            graphs_dir = spec_outdir / "Graphs"
            curves_dir = spec_outdir / "Curves"

            graphs_dir.mkdir(parents=True, exist_ok=True)
            curves_dir.mkdir(parents=True, exist_ok=True)
            if save_full_process:
                full_process_dir.mkdir(parents=True, exist_ok=True)

            start = time.perf_counter()

            run_sim(
                n_instances,
                n_processes_per_instance,
                n_vertices_full,
                p_edges,
                n_states,
                n_edge_types,
                fractions_initial,
                allowed_edges,
                inv_edge_rates,
                allowed_vertices,
                inv_vertex_rates,
                time_grid,
                N_time_bins,
                T_max,
                paths.sim_id,
                graphs_dir,
                curves_dir,
                paths.output_root,
                stability_checker,
                num_workers=num_workers,
                nice_level=nice_level,
                chunk_size=chunk_size,
                graph_model=graph_model,
                poisson_lam=poisson_lam,
                poisson_kmin=poisson_kmin,
                poisson_kmax=poisson_kmax,
                poisson_n_iter=poisson_n_iter,
                model_name=model_name,
                beta=None,
                gamma=None,
                edge_rates=edge_rates,
                vertex_rates=vertex_rates,
                edge_rate_rule=edge_rate_rule,
                contact_rule=contact_rule,
                voter_rate=voter_rate,
                save_full_process=save_full_process,
                full_process_dir=full_process_dir,
            )

            end = time.perf_counter()
            elapsed_time = end - start
            n_realizations = n_instances * n_processes_per_instance
            print(
                f"voter_rate={voter_rate}, N={n_vertices_full}, k={mean_degree}: "
                f"{n_realizations} realizations in {elapsed_time:.6f} seconds "
                f"({elapsed_time / n_realizations:.6f} seconds per realization)"
            )

    whole_end = time.perf_counter()
    print("execution time =", whole_end - whole_start)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
