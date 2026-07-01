import time
import multiprocessing

import numpy as np

from step_undirected import prep_rates
from time_grid import make_time_grid
from sim_unit_undirected import run_sim
from run_paths import make_run_paths


def value_output_label(value: float) -> str:
    text = f"{value:g}"
    if "." not in text:
        text = f"{value:.1f}"
    return text.replace(".", "p")


def sis_parameter_output_label(beta: float, gamma: float) -> str:
    return f"beta_{value_output_label(beta)}_gamma_{value_output_label(gamma)}"


def truncated_power_law_mean_degree(exponent, kmin, kmax):
    ks = np.arange(kmin, kmax + 1, dtype=float)
    weights = ks ** (-exponent)
    weights /= weights.sum()
    return float(np.sum(ks * weights))


def main():
    whole_start = time.perf_counter()

    # User-defined run parameters.
    model_name = "SIS"

    n_instances = 1
    n_vertices_values = [4000]  # List of vertex counts to simulate
    initial_infected_fraction = 0.05

    process_multiplier = 1
    n_processes_per_instance_override = 2000
    chunk_size = 1
    num_workers = 5
    nice_level = 10
    save_full_process = False
    save_initial_vertex_states = True

    # beta_values = [0.25, 0.33, 0.5, 1.0]  # Infection rates to simulate
    beta_values = [0.5]  # Infection rates to simulate
    gamma = 1.0

    graph_model = "poisson"  # Options: "poisson", "k_regular", "power_law"
    poisson_lam = 5
    poisson_kmin = 3
    poisson_kmax = 20
    poisson_n_iter = 100
    regular_degree = 5
    regular_n_iter = 100
    power_law_exponent = 2.5
    power_law_kmin = 3
    power_law_kmax = 30
    power_law_n_iter = 100

    if graph_model == "poisson":
        mean_degree_values = [poisson_lam]
    elif graph_model == "k_regular":
        mean_degree_values = [regular_degree]
    elif graph_model == "power_law":
        mean_degree_values = [
            truncated_power_law_mean_degree(
                power_law_exponent, power_law_kmin, power_law_kmax
            )
        ]
    else:
        raise ValueError(f"Unknown graph_model={graph_model!r}")

    time_grid_safety = 7
    time_grid_fine_factor = 5

    # Derived SIS parameters (state 0 is S, 1 is I).
    paths = make_run_paths(__file__, model_name)
    fractions_initial = np.array([initial_infected_fraction])
    n_states = 2
    n_edge_types = n_states * (n_states + 1) // 2

    # Vertex state order: S, I. Infected vertices recover at rate gamma.
    vertex_rates = np.array([-1.0, gamma])
    allowed_vertices, inv_vertex_rates = prep_rates(vertex_rates)

    print(
        f"Running {model_name} simulations: {n_instances} instances, "
        f"{n_vertices_values} vertices, "
        f"beta_values = {beta_values}, gamma = {gamma}, "
        f"poisson_lam = {poisson_lam}, poisson_kmin = {poisson_kmin}, "
        f"poisson_kmax = {poisson_kmax}, "
        f"seeded with probability {initial_infected_fraction} "
        f"(processes per instance override = "
        f"{n_processes_per_instance_override})\n"
        f"Output directory: {paths.base_outdir}\n"
    )

    for beta in beta_values:
        beta_dir = paths.base_outdir / sis_parameter_output_label(beta, gamma)
        full_process_dir = beta_dir / "FullProcess"

        # Edge type order for two states: SS, SI, II.
        edge_rates = np.array([-1.0, beta, -1.0])
        allowed_edges, inv_edge_rates = prep_rates(edge_rates)

        if n_edge_types != len(edge_rates):
            print(
                f"Warning: n_edge_types = {n_edge_types} does not match length of edge_rates = {len(edge_rates)}. Check parameters."
            )

        print(f"[info] beta = {beta}; output directory: {beta_dir}")

        for n_vertices_full in n_vertices_values:
            for mean_degree in mean_degree_values:

                if mean_degree <= n_vertices_full:

                    p_edges = mean_degree / (n_vertices_full - 1)

                    n_processes_per_instance = n_processes_per_instance_override

                    T_max, N_time_bins, time_grid = make_time_grid(
                        n_vertices_full,
                        mean_degree,
                        lambda_rate=beta,
                        safety=time_grid_safety,
                        fine_factor=time_grid_fine_factor,
                    )

                    stability_checker = [n_processes_per_instance]

                    if graph_model == "power_law":
                        graph_out_label = (
                            f"power_law_N{n_vertices_full}_"
                            f"exp{value_output_label(power_law_exponent)}_"
                            f"kmin{power_law_kmin}_kmax{power_law_kmax}_"
                            f"kmean{value_output_label(mean_degree)}"
                        )
                    else:
                        graph_out_label = f"{graph_model}_N{n_vertices_full}_k{value_output_label(mean_degree)}"

                    spec_outdir = beta_dir / graph_out_label

                    graphs_dir = spec_outdir / "Graphs"
                    curves_dir = spec_outdir / "Curves"
                    initial_conditions_dir = spec_outdir / "InitialConditions"

                    graphs_dir.mkdir(parents=True, exist_ok=True)
                    curves_dir.mkdir(parents=True, exist_ok=True)
                    if save_full_process:
                        full_process_dir.mkdir(parents=True, exist_ok=True)
                    if save_initial_vertex_states:
                        initial_conditions_dir.mkdir(parents=True, exist_ok=True)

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
                        regular_degree=regular_degree,
                        regular_n_iter=regular_n_iter,
                        power_law_exponent=power_law_exponent,
                        power_law_kmin=power_law_kmin,
                        power_law_kmax=power_law_kmax,
                        power_law_n_iter=power_law_n_iter,
                        model_name=model_name,
                        beta=beta,
                        gamma=gamma,
                        edge_rates=edge_rates,
                        vertex_rates=vertex_rates,
                        save_full_process=save_full_process,
                        full_process_dir=full_process_dir,
                        save_initial_vertex_states=save_initial_vertex_states,
                        initial_conditions_dir=initial_conditions_dir,
                    )

                    end = time.perf_counter()
                    elapsed_time = end - start
                    n_realizations = n_instances * n_processes_per_instance
                    print(
                        f"beta={beta}, {graph_out_label}: "
                        f"{n_realizations} realizations in {elapsed_time:.6f} seconds "
                        f"({elapsed_time / n_realizations:.6f} seconds per realization)"
                    )

    whole_end = time.perf_counter()
    print("execution time =", whole_end - whole_start)


if __name__ == "__main__":
    multiprocessing.freeze_support()  # for Windows support
    main()
