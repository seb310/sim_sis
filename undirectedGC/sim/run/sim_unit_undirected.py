"""
Run continuous-time simulations on undirected random graphs.

This module builds graph instances, runs independent realizations in parallel,
projects trajectories onto a common time grid, and writes graph, curve, timing,
and optional full-process outputs. The simulation unit is shared by SI, SIS,
and voter-model runners; model-specific behavior is selected through edge-rate,
contact, and vertex-event rules supplied by the top-level runner.
"""

import numpy as np
import os
import time
import multiprocessing
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from check_disk_space import check_disk_space
from graph_undirected import (
    generate_undirected_ER_graph,
    generate_undirected_poisson_graph,
    generate_undirected_k_regular_graph,
    generate_undirected_power_law_graph,
    sort_v1_by_v2,
    take_largest_connected_component,
    v1_pointer,
    v2_pointer,
)
from step_undirected import (
    CONTACT_RULE_INFECTION,
    EDGE_RATE_RULE_STATE,
    find_edge_types,
    init_edge_events,
    init_vertex_events,
    initial_vertex_states_SI_probability,
    step,
)
from time_grid import update_online_mean_var


def count_SI_edges_from_Skm(Skm_current: np.ndarray) -> int:
    """
    Count state-0/state-1 edges from the Skm matrix.

    For SI/SIS models, state 0 is susceptible and state 1 is infected, so this
    is the number of SI edges. For voter-model runs, the same calculation counts
    discordant edges incident to state-0 vertices, i.e. state-0 nodes' state-1
    neighbours.

    Parameters
    ----------
    Skm_current : np.ndarray
        Matrix where Skm[k, m] is the number of state-0 nodes with degree k and
        m state-1 neighbours.

    Returns
    -------
    int
        Total number of state-0/state-1 edges.
    """
    m_vals = np.arange(Skm_current.shape[1])
    return np.sum(Skm_current * m_vals[None, :])


# Worker initializer to lower priority and seed RNG so workers don't overburden the PC
def _worker_initializer(
    nice_level: int, allowed_cores: list[int], seed_offset: int = 0
) -> None:
    """
    Initialize a worker process by lowering its priority, pinning it to allowed
    CPU cores, and seeding the random number generator.

    Parameters
    ----------
    nice_level : int
        The nice level to set for the worker process.
    allowed_cores : list[int]
        The CPU cores that the worker process is allowed to run on.
    seed_offset : int, optional
        An offset to add to the RNG seed, by default 0.
    """
    # lower priority
    try:
        os.nice(nice_level)
    except Exception:
        pass

    # hard pin worker to allowed cores
    try:
        os.sched_setaffinity(0, allowed_cores)
    except AttributeError:
        # non-Linux systems
        pass

    # seed RNG
    seed = (int(time.time() * 1e6) + os.getpid() + int(seed_offset)) % (2**32 - 1)
    np.random.seed(seed)


# Run a single independent realization (safe to execute in a worker process)
def run_one_realization(args: tuple) -> tuple:
    """
    Run a single realization of the selected binary-state dynamics on an undirected graph.

    Parameters
    ----------
    args : tuple
        A tuple containing all the necessary parameters for the simulation.

    Returns
    -------
    tuple
        A tuple containing the projected counts, Skm, Ikm, SI edges, S times SI edges,
        current time, raw times, and raw vertex states.
    """
    (
        N_vertices_full,
        N_vertices_in_LCC,
        v1_sorted,
        v2_sorted_by_v1,
        v1_sorted_by_v2,
        edge_ids_sorted_by_v2,
        deg,
        ptr_v1,
        ptr_v2,
        N_edges,
        n_states,
        n_edge_types,
        fractions_initial,
        allowed_edges,
        inv_edge_rates,
        allowed_vertices,
        inv_vertex_rates,
        time_grid_t,
        N_time_bins,
        T_max,
        k_max_global,
        edge_rate_rule,
        contact_rule,
        voter_rate,
        save_full_process,
        save_initial_vertex_states,
    ) = args

    # INITIALIZE STATES
    # vertex_states = initial_vertex_states_SI_probability(N_vertices_in_LCC,np.arange(N_vertices_in_LCC), fractions_initial)
    vertex_states = initial_vertex_states_SI_probability(
        N_vertices_in_LCC, np.arange(N_vertices_in_LCC), fractions_initial
    )

    n_reinitializations = 0
    while np.count_nonzero(vertex_states) == 0:
        n_reinitializations += 1

        vertex_states = initial_vertex_states_SI_probability(
            N_vertices_in_LCC, np.arange(N_vertices_in_LCC), fractions_initial
        )

        if n_reinitializations > 10:
            raise RuntimeError(
                ">10 reinitializations of initial state with no infected nodes. Check parameters."
            )

    if n_reinitializations > 0:
        print(
            f"Reinitialized initial state {n_reinitializations} time(s) because I(t=0)=0"
        )

    # Optional t=0 snapshot for empirical initial covariance calculations.
    initial_vertex_states = (
        vertex_states.astype(np.int8, copy=True) if save_initial_vertex_states else None
    )

    not_vertex_states = ~vertex_states
    edge_types = find_edge_types(v1_sorted, v2_sorted_by_v1, vertex_states, n_states)
    edge_events = init_edge_events(
        edge_types,
        allowed_edges,
        inv_edge_rates,
        edge_rate_rule=edge_rate_rule,
        voter_rate=voter_rate,
        v1_sorted=v1_sorted,
        v2_sorted_by_v1=v2_sorted_by_v1,
        vertex_states=vertex_states,
        deg=deg,
    )
    vertex_events = init_vertex_events(
        vertex_states, allowed_vertices, inv_vertex_rates, N_edges
    )

    events = np.vstack((edge_events, vertex_events))

    raw_times = [] if save_full_process else None
    vertex_states_in_time = [] if save_full_process else None

    current_time = 0.0
    current_counts = np.bincount(vertex_states, minlength=n_states)

    m = np.zeros(N_vertices_in_LCC, dtype=np.int64)

    # each edge contributes symmetrically
    np.add.at(m, v1_sorted, vertex_states[v2_sorted_by_v1])
    np.add.at(m, v2_sorted_by_v1, vertex_states[v1_sorted])

    is_S = vertex_states == 0  # susceptible only
    is_I = ~is_S

    k_vals = deg[is_S]
    m_vals = m[is_S]

    k_vali = deg[is_I]
    m_vali = m[is_I]

    Skm_current = np.zeros((k_max_global + 1, k_max_global + 1), dtype=np.int32)
    Ikm_current = np.zeros((k_max_global + 1, k_max_global + 1), dtype=np.int32)

    np.add.at(Skm_current, (k_vals, m_vals), 1)
    np.add.at(Ikm_current, (k_vali, m_vali), 1)

    check = 1
    grid_index = 0

    projected_counts = np.empty((N_time_bins, n_states), dtype=np.int64)
    projected_Skm = np.empty(
        (N_time_bins, k_max_global + 1, k_max_global + 1), dtype=np.int32
    )
    projected_Ikm = np.empty_like(projected_Skm)
    projected_SI_edges = np.empty(N_time_bins, dtype=np.int64)
    projected_S_times_SI_edges = np.empty(N_time_bins, dtype=np.int64)

    while current_time < T_max and check:
        SI_edges_current = count_SI_edges_from_Skm(Skm_current)

        counts_snapshot = current_counts.copy()
        Skm_snapshot = Skm_current.copy()
        Ikm_snapshot = Ikm_current.copy()
        S_times_SI_edges_current = current_counts[0] * SI_edges_current

        if save_full_process:
            raw_times.append(current_time)
            vertex_states_in_time.append(vertex_states.copy())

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
            current_time,
            current_counts,
            Skm_current,
            Ikm_current,
            edge_rate_rule=edge_rate_rule,
            contact_rule=contact_rule,
            voter_rate=voter_rate,
        )

        while grid_index < N_time_bins and time_grid_t[grid_index] < current_time:
            projected_counts[grid_index] = counts_snapshot
            projected_Skm[grid_index] = Skm_snapshot
            projected_Ikm[grid_index] = Ikm_snapshot
            projected_SI_edges[grid_index] = SI_edges_current
            projected_S_times_SI_edges[grid_index] = S_times_SI_edges_current
            grid_index += 1

    if grid_index < N_time_bins:
        SI_edges_current = count_SI_edges_from_Skm(Skm_current)
        S_times_SI_edges_current = current_counts[0] * SI_edges_current
        while grid_index < N_time_bins:
            projected_counts[grid_index] = current_counts
            projected_Skm[grid_index] = Skm_current
            projected_Ikm[grid_index] = Ikm_current
            projected_SI_edges[grid_index] = SI_edges_current
            projected_S_times_SI_edges[grid_index] = S_times_SI_edges_current
            grid_index += 1

    if save_full_process:
        raw_times = np.asarray(raw_times, dtype=np.float64)
        raw_vertex_states = np.asarray(vertex_states_in_time, dtype=np.int8)
    else:
        raw_times = None
        raw_vertex_states = None

    return (
        projected_counts,
        projected_Skm,
        projected_Ikm,
        projected_SI_edges,
        projected_S_times_SI_edges,
        current_time,
        raw_times,
        raw_vertex_states,
        initial_vertex_states,
    )


def run_realization_chunk(args: tuple) -> list:
    """
    Run a chunk of realizations of the selected binary-state dynamics on undirected graphs.

    Parameters
    ----------
    args : tuple
        A tuple containing the chunk size and the arguments template for each realization.

    Returns
    -------
    list
        A list of results from each realization in the chunk.
    """
    chunk_size, args_template = args
    results = []

    for i in range(chunk_size):
        results.append(run_one_realization(args_template))

    return results


def run_sim(
    N_instances: int,
    N_processes_per_instance: int,
    N_vertices_full: int,
    p_edges: float,
    n_states: int,
    n_edge_types: int,
    fractions_initial: np.ndarray,
    allowed_edges: np.ndarray,
    inv_edge_rates: np.ndarray,
    allowed_vertices: np.ndarray,
    inv_vertex_rates: np.ndarray,
    time_grid_t: np.ndarray,
    N_time_bins: int,
    T_max: float,
    filename: str,
    graphs_dir: str,
    curves_dir: str,
    hrcak: str,
    stability_checker: list[int] = None,
    num_workers: int = None,
    nice_level: int = 10,
    chunk_size: int = 1,
    graph_model: str = "poisson",
    poisson_lam: float = 5,
    poisson_kmin: int = 3,
    poisson_kmax: int = 20,
    poisson_n_iter: int = 100,
    regular_degree: int = 5,
    regular_n_iter: int = 100,
    power_law_exponent: float = 2.5,
    power_law_kmin: int = 3,
    power_law_kmax: int = 20,
    power_law_n_iter: int = 100,
    model_name: str = None,
    beta: float = None,
    gamma: float = None,
    edge_rates: np.ndarray = None,
    vertex_rates: np.ndarray = None,
    edge_rate_rule: str = EDGE_RATE_RULE_STATE,
    contact_rule: str = CONTACT_RULE_INFECTION,
    voter_rate: float = None,
    save_full_process: bool = False,
    full_process_dir: str = None,
    save_initial_vertex_states: bool = False,
    initial_conditions_dir: str = None,
) -> None:
    """
    Run the selected binary-state dynamics simulation on undirected graphs for multiple instances and processes.

    Parameters
    ----------
    N_instances : int
        Number of instances to run.
    N_processes_per_instance : int
        Number of processes to run per instance.
    N_vertices_full : int
        Total number of vertices in the graph.
    p_edges : float
        Probability of edge formation in the graph.
    n_states : int
        Number of states in the selected model.
    n_edge_types : int
        Number of edge types in the selected model.
    fractions_initial : np.ndarray
        Initial fractions of each state in the selected model.
    allowed_edges : np.ndarray
        Allowed edge types for the selected model.
    inv_edge_rates : np.ndarray
        Inverse rates for each edge type in the selected model.
    allowed_vertices : np.ndarray
        Allowed vertex types for the selected model.
    inv_vertex_rates : np.ndarray
        Inverse rates for each vertex type in the selected model.
    time_grid_t : np.ndarray
        Time grid for the simulation.
    N_time_bins : int
        Number of time bins in the simulation.
    T_max : float
        Maximum simulation time.
    filename : str
        Base filename for saving results.
    graphs_dir : str
        Directory to save graph data.
    curves_dir : str
        Directory to save curve data.
    hrcak : str
        Path to the hrcak directory for disk space checking.
    stability_checker : list[int], optional
        List of process counts at which to save intermediate results, by default None.
    num_workers : int, optional
        Number of worker processes to use, by default None (uses half of available cores).
    nice_level : int, optional
        Nice level to set for worker processes, by default 10.
    chunk_size : int, optional
        Number of realizations to run in each chunk, by default 1.
    graph_model : str, optional
        Graph model to use ("er", "poisson", "k_regular", "power_law"), by default "poisson".
    poisson_lam : float, optional
        Lambda parameter for the Poisson graph model, by default 5.
    poisson_kmin : int, optional
        Minimum degree for the Poisson graph model, by default 3.
    poisson_kmax : int, optional
        Maximum degree for the Poisson graph model, by default 20.
    poisson_n_iter : int, optional
        Number of iterations for the Poisson graph model, by default 100.
    regular_degree : int, optional
        Degree for the k-regular graph model, by default 5.
    regular_n_iter : int, optional
        Number of iterations for the k-regular graph model, by default 100.
    power_law_exponent : float, optional
        Exponent for the power-law graph model, by default 2.5.
    power_law_kmin : int, optional
        Minimum degree for the power-law graph model, by default 3.
    power_law_kmax : int, optional
        Maximum degree for the power-law graph model, by default 20.
    power_law_n_iter : int, optional
        Number of iterations for the power-law graph model, by default 100.
    model_name : str, optional
        Name of the binary-state model, by default None.
    beta : float, optional
        Infection rate for the SIS model, by default None.
    gamma : float, optional
        Recovery rate for the SIS model, by default None.
    edge_rates : np.ndarray, optional
        Edge rates for the selected model, by default None.
    vertex_rates : np.ndarray, optional
        Vertex rates for the selected model, by default None.
    save_full_process : bool, optional
        Whether to save the full process data for each realization, by default False.
    full_process_dir : str, optional
        Directory to save full process data, required if save_full_process is True.
    save_initial_vertex_states : bool, optional
        Whether to save the initial vertex state vector for each realization, by default False.
    initial_conditions_dir : str, optional
        Directory to save initial vertex state snapshots, required if
        save_initial_vertex_states is True.

    Raises
    ------
    ValueError
        If save_full_process is True and full_process_dir is None.
    RuntimeError
        If there are not enough CPU cores to reserve for the main process.
    """

    if save_full_process and full_process_dir is None:
        raise ValueError(
            "full_process_dir must be provided when save_full_process=True"
        )

    if save_initial_vertex_states and initial_conditions_dir is None:
        raise ValueError(
            "initial_conditions_dir must be provided when save_initial_vertex_states=True"
        )

    if full_process_dir is not None:
        full_process_dir = Path(full_process_dir)

    if initial_conditions_dir is not None:
        initial_conditions_dir = Path(initial_conditions_dir)

    if save_full_process:
        full_process_dir.mkdir(parents=True, exist_ok=True)

    if save_initial_vertex_states:
        initial_conditions_dir.mkdir(parents=True, exist_ok=True)

    cpu_total = multiprocessing.cpu_count()
    N_RESERVED_CORES = 2

    if cpu_total <= N_RESERVED_CORES:
        raise RuntimeError("Not enough CPU cores to reserve")

    allowed_cores = list(range(cpu_total - N_RESERVED_CORES))

    try:
        os.sched_setaffinity(0, allowed_cores)
        print(f"Main process pinned to cores: {allowed_cores}")
        print(
            f"Reserved free cores: {list(range(cpu_total - N_RESERVED_CORES, cpu_total))}"
        )
    except Exception:
        pass

    # Default serial/realization-parallel behavior follows
    i_instance = 0
    n_valid_graphs = 0  # when there is not enough sources to infect in desired numbers, we discard that graph
    # ******
    t_max_reached = []
    # ******
    if graph_model == "poisson":
        k_max_global = poisson_kmax
    elif graph_model == "k_regular":
        k_max_global = regular_degree
    elif graph_model == "power_law":
        k_max_global = power_law_kmax
    elif graph_model == "er":
        k_max_global = N_vertices_full - 1
    else:
        raise ValueError(f"Unknown graph model: {graph_model}")

    while n_valid_graphs < N_instances:

        ###################
        # CONSTRUCT GRAPH #
        ###################

        # did not want to rename everything to go back to full from the giant component
        # N_vertices_in_LCC = N_vertices_full
        # v1_sorted , v2_sorted_by_v1 = generate_undirected_ER_graph(
        # N_vertices_full, p_edges
        # )

        if graph_model == "er":
            v1_sorted_full_idx, v2_sorted_by_v1_full_idx = generate_undirected_ER_graph(
                N_vertices_full, p_edges
            )

        elif graph_model == "poisson":
            v1_sorted_full_idx, v2_sorted_by_v1_full_idx = (
                generate_undirected_poisson_graph(
                    N_vertices=N_vertices_full,
                    lam=poisson_lam,
                    kmin=poisson_kmin,
                    kmax=poisson_kmax,
                    n_iter=poisson_n_iter,
                )
            )

        elif graph_model == "k_regular":
            v1_sorted_full_idx, v2_sorted_by_v1_full_idx = (
                generate_undirected_k_regular_graph(
                    N_vertices=N_vertices_full,
                    degree=regular_degree,
                    n_iter=regular_n_iter,
                )
            )

        elif graph_model == "power_law":
            v1_sorted_full_idx, v2_sorted_by_v1_full_idx = (
                generate_undirected_power_law_graph(
                    N_vertices=N_vertices_full,
                    exponent=power_law_exponent,
                    kmin=power_law_kmin,
                    kmax=power_law_kmax,
                    n_iter=power_law_n_iter,
                )
            )

        else:
            raise ValueError(f"Unknown graph model: {graph_model}")

        N_vertices_in_LCC, v1_sorted, v2_sorted_by_v1 = (
            take_largest_connected_component(
                N_vertices_full, v1_sorted_full_idx, v2_sorted_by_v1_full_idx
            )
        )

        if N_vertices_in_LCC == 0:  # figure out what to expect and keep it ijn a few %
            i_instance += 1
            continue

        v1_sorted_by_v2, v2_sorted, edge_ids_sorted_by_v2 = sort_v1_by_v2(
            v1_sorted, v2_sorted_by_v1
        )

        N_edges = len(v1_sorted)

        deg = np.zeros(N_vertices_in_LCC, dtype=np.int64)
        # k_max_global = N_vertices_full - 1  -> different instances have different k_max,
        # but we want an average over instances so we put a global cap on this

        np.add.at(deg, v1_sorted, 1)
        np.add.at(deg, v2_sorted_by_v1, 1)

        k_max_real = deg.max()

        print("k_max_real", k_max_real, "k_max_global", k_max_global)

        if k_max_real > k_max_global:
            print(
                f"ALERT: k_max_real={k_max_real} > k_max_global={k_max_global} "
                f"(graph instance <you didnt define it for nonparalel>)"
            )

        N_2edges = np.sum(deg * (deg - 1) // 2)

        ptr_v1 = v1_pointer(v1_sorted, N_vertices_in_LCC)
        ptr_v2 = v2_pointer(v2_sorted, N_vertices_in_LCC)

        mean_degree_label = p_edges * (N_vertices_full - 1)

        graph_path = (
            graphs_dir
            / f"graph_{graph_model}_undirected_instanceNo{n_valid_graphs:04d}_N{N_vertices_full}_Nconnected{N_vertices_in_LCC}_k{mean_degree_label}_k_max_{k_max_real}_k_cutoff_{k_max_global}_{filename}.npz"
        )
        check_disk_space(hrcak, min_free_GB=5)
        np.savez_compressed(
            graph_path,
            instance_number=n_valid_graphs,
            graph_model=graph_model,
            N_vertices_full=N_vertices_full,
            p_edges=p_edges,
            mean_degree_label=mean_degree_label,
            N_vertices_in_LCC=N_vertices_in_LCC,
            N_2edges=N_2edges,
            v1_sorted=v1_sorted,
            v2_sorted_by_v1=v2_sorted_by_v1,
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
        )

        ######################################
        # ZEROING THE IN_ONE_INSTANCE ARRAYS #
        ######################################

        mean_counts_in_time_in_one_instance = np.zeros((N_time_bins, n_states))
        M2_counts_in_time_in_one_instance = np.zeros((N_time_bins, n_states))

        mean_SI_edges_in_time_in_one_instance = np.zeros(N_time_bins)
        M2_SI_edges_in_time_in_one_instance = np.zeros(N_time_bins)

        mean_S_times_SI_edges_in_time_in_one_instance = np.zeros(N_time_bins)
        M2_S_times_SI_edges_in_time_in_one_instance = np.zeros(N_time_bins)

        mean_Skm_in_time_in_one_instance = np.zeros(
            (N_time_bins, k_max_global + 1, k_max_global + 1), dtype=np.float64
        )

        M2_Skm_in_time_in_one_instance = np.zeros_like(mean_Skm_in_time_in_one_instance)

        mean_Ikm_in_time_in_one_instance = np.zeros(
            (N_time_bins, k_max_global + 1, k_max_global + 1), dtype=np.float64
        )

        M2_Ikm_in_time_in_one_instance = np.zeros_like(mean_Ikm_in_time_in_one_instance)

        initial_vertex_states_in_one_instance = (
            np.empty(
                (N_processes_per_instance, N_vertices_in_LCC),
                dtype=np.int8,
            )
            if save_initial_vertex_states
            else None
        )

        # Parallel execution of processes (each realization is independent)
        if N_processes_per_instance <= 0:
            continue

        # num_workers=None → polite default (half cores)
        # num_workers=int  → explicit override

        usable_cores = len(allowed_cores)

        if num_workers is None:
            _n_workers = (
                usable_cores - 2
            )  # max(1, usable_cores // 2)   # polite default
        else:
            _n_workers = max(1, min(int(num_workers), usable_cores))

        # never spawn more workers than allowed cores
        _n_workers = min(_n_workers, len(allowed_cores))
        MAX_IN_FLIGHT = _n_workers  # 2 * _n_workers

        print(f"Workers pinned to cores: {sorted(allowed_cores)}")
        print(
            f"Reserved free cores: {list(range(cpu_total - N_RESERVED_CORES, cpu_total))}"
        )
        print(
            f"Scheduling {N_processes_per_instance} realizations "
            f"using {_n_workers} workers, chunk_size={chunk_size}, "
            f"MAX_IN_FLIGHT={MAX_IN_FLIGHT}"
        )

        args_template = (
            N_vertices_full,
            N_vertices_in_LCC,
            v1_sorted,
            v2_sorted_by_v1,
            v1_sorted_by_v2,
            edge_ids_sorted_by_v2,
            deg,
            ptr_v1,
            ptr_v2,
            N_edges,
            n_states,
            n_edge_types,
            fractions_initial,
            allowed_edges,
            inv_edge_rates,
            allowed_vertices,
            inv_vertex_rates,
            time_grid_t,
            N_time_bins,
            T_max,
            k_max_global,
            edge_rate_rule,
            contact_rule,
            voter_rate,
            save_full_process,
            save_initial_vertex_states,
        )

        # reset running statistics (already zeroed above)
        processed = 0

        # Use ProcessPoolExecutor; workers lowered in priority in initializer
        try:
            with ProcessPoolExecutor(
                max_workers=_n_workers,
                initializer=_worker_initializer,
                initargs=(nice_level, allowed_cores, 0),
            ) as executor:

                futures = set()

                remaining = N_processes_per_instance

                while remaining > 0 or futures:

                    while remaining > 0 and len(futures) < MAX_IN_FLIGHT:
                        this_chunk = min(chunk_size, remaining)
                        remaining -= this_chunk

                        futures.add(
                            executor.submit(
                                run_realization_chunk, (this_chunk, args_template)
                            )
                        )

                    done, futures = wait(futures, return_when=FIRST_COMPLETED)

                    for fut in done:
                        chunk_results = fut.result()

                        for (
                            projected_counts,
                            projected_Skm,
                            projected_Ikm,
                            projected_SI_edges,
                            projected_S_times_SI_edges,
                            current_time,
                            raw_times,
                            raw_vertex_states,
                            initial_vertex_states,
                        ) in chunk_results:

                            if processed >= N_processes_per_instance:
                                break

                            process_number = processed + 1

                            if save_initial_vertex_states:
                                initial_vertex_states_in_one_instance[processed] = (
                                    initial_vertex_states
                                )

                            if save_full_process:
                                full_process_path = full_process_dir / (
                                    f"full_process_instanceNo{n_valid_graphs:04d}_"
                                    f"processNo{process_number:06d}_"
                                    f"N{N_vertices_full}_"
                                    f"Nconnected{N_vertices_in_LCC}_"
                                    f"k{mean_degree_label}_"
                                    f"k_max_{k_max_real}_"
                                    f"k_cutoff_{k_max_global}_"
                                    f"{filename}.npz"
                                )
                                check_disk_space(hrcak, min_free_GB=5)
                                np.savez_compressed(
                                    full_process_path,
                                    seed_style="probability",
                                    model_name=model_name,
                                    beta=beta,
                                    gamma=gamma,
                                    edge_rates=edge_rates,
                                    vertex_rates=vertex_rates,
                                    edge_rate_rule=edge_rate_rule,
                                    contact_rule=contact_rule,
                                    voter_rate=voter_rate,
                                    fractions_initial=fractions_initial,
                                    instance_number=n_valid_graphs,
                                    process_number=process_number,
                                    graph_model=graph_model,
                                    N_vertices_full=N_vertices_full,
                                    p_edges=p_edges,
                                    mean_degree_label=mean_degree_label,
                                    N_vertices_in_LCC=N_vertices_in_LCC,
                                    raw_times=raw_times,
                                    raw_vertex_states=raw_vertex_states,
                                )

                            t_max_reached.append(current_time)

                            (
                                mean_counts_in_time_in_one_instance,
                                M2_counts_in_time_in_one_instance,
                            ) = update_online_mean_var(
                                projected_counts,
                                processed,
                                mean_counts_in_time_in_one_instance,
                                M2_counts_in_time_in_one_instance,
                            )

                            (
                                mean_Skm_in_time_in_one_instance,
                                M2_Skm_in_time_in_one_instance,
                            ) = update_online_mean_var(
                                projected_Skm,
                                processed,
                                mean_Skm_in_time_in_one_instance,
                                M2_Skm_in_time_in_one_instance,
                            )

                            (
                                mean_Ikm_in_time_in_one_instance,
                                M2_Ikm_in_time_in_one_instance,
                            ) = update_online_mean_var(
                                projected_Ikm,
                                processed,
                                mean_Ikm_in_time_in_one_instance,
                                M2_Ikm_in_time_in_one_instance,
                            )

                            (
                                mean_SI_edges_in_time_in_one_instance,
                                M2_SI_edges_in_time_in_one_instance,
                            ) = update_online_mean_var(
                                projected_SI_edges,
                                processed,
                                mean_SI_edges_in_time_in_one_instance,
                                M2_SI_edges_in_time_in_one_instance,
                            )

                            (
                                mean_S_times_SI_edges_in_time_in_one_instance,
                                M2_S_times_SI_edges_in_time_in_one_instance,
                            ) = update_online_mean_var(
                                projected_S_times_SI_edges,
                                processed,
                                mean_S_times_SI_edges_in_time_in_one_instance,
                                M2_S_times_SI_edges_in_time_in_one_instance,
                            )

                            # checker
                            mean_S = mean_counts_in_time_in_one_instance[:, 0]
                            mean_S_from_Skm = mean_Skm_in_time_in_one_instance.sum(
                                axis=(1, 2)
                            )
                            diff_S = mean_S - mean_S_from_Skm
                            max_abs_diff_S = np.max(np.abs(diff_S))

                            mean_I = mean_counts_in_time_in_one_instance[:, 1]
                            mean_I_from_Ikm = mean_Ikm_in_time_in_one_instance.sum(
                                axis=(1, 2)
                            )
                            diff_I = mean_I - mean_I_from_Ikm
                            max_abs_diff_I = np.max(np.abs(diff_I))

                            processed += 1

                            if processed % 100 == 0:
                                print(
                                    f"[instance {n_valid_graphs}] processed {processed}/{N_processes_per_instance}"
                                )

                            if processed in stability_checker:
                                if save_initial_vertex_states:
                                    initial_conditions_path = (
                                        initial_conditions_dir
                                        / f"initial_vertex_states_instanceNo{n_valid_graphs:04d}_"
                                        f"Nprocesses{processed}_"
                                        f"N{N_vertices_full}_"
                                        f"Nconnected{N_vertices_in_LCC}_"
                                        f"k{mean_degree_label}_"
                                        f"k_max_{k_max_real}_"
                                        f"k_cutoff_{k_max_global}_"
                                        f"{filename}.npz"
                                    )
                                    check_disk_space(hrcak, min_free_GB=5)
                                    np.savez_compressed(
                                        initial_conditions_path,
                                        seed_style="probability",
                                        model_name=model_name,
                                        beta=beta,
                                        gamma=gamma,
                                        edge_rates=edge_rates,
                                        vertex_rates=vertex_rates,
                                        edge_rate_rule=edge_rate_rule,
                                        contact_rule=contact_rule,
                                        voter_rate=voter_rate,
                                        fractions_initial=fractions_initial,
                                        instance_number=n_valid_graphs,
                                        graph_model=graph_model,
                                        N_vertices_full=N_vertices_full,
                                        p_edges=p_edges,
                                        mean_degree_label=mean_degree_label,
                                        N_vertices_in_LCC=N_vertices_in_LCC,
                                        N_processes=processed,
                                        initial_vertex_states=initial_vertex_states_in_one_instance[
                                            :processed
                                        ],
                                    )

                                curves_path = (
                                    curves_dir
                                    / f"curves_instanceNo{n_valid_graphs:04d}_Nprocesses{processed}_N{N_vertices_full}_Nconnected{N_vertices_in_LCC}_k{mean_degree_label}_k_max_{k_max_real}_k_cutoff_{k_max_global}_{filename}.npz"
                                )
                                check_disk_space(hrcak, min_free_GB=5)
                                cov_S_SI_edges = (
                                    mean_S_times_SI_edges_in_time_in_one_instance
                                    - mean_counts_in_time_in_one_instance[:, 0]
                                    * mean_SI_edges_in_time_in_one_instance
                                )
                                np.savez_compressed(
                                    curves_path,
                                    seed_style="probability",
                                    model_name=model_name,
                                    beta=beta,
                                    gamma=gamma,
                                    edge_rates=edge_rates,
                                    vertex_rates=vertex_rates,
                                    edge_rate_rule=edge_rate_rule,
                                    contact_rule=contact_rule,
                                    voter_rate=voter_rate,
                                    fractions_initial=fractions_initial,
                                    instance_number=n_valid_graphs,
                                    graph_model=graph_model,
                                    N_vertices_full=N_vertices_full,
                                    p_edges=p_edges,
                                    mean_degree_label=mean_degree_label,
                                    N_vertices_in_LCC=N_vertices_in_LCC,
                                    N_processes=processed,
                                    time_grid=time_grid_t,
                                    mean_fractions=mean_counts_in_time_in_one_instance
                                    / N_vertices_in_LCC,
                                    var_fractions=(
                                        M2_counts_in_time_in_one_instance
                                        / (N_vertices_in_LCC**2)
                                        / max(1, processed - 1)
                                    ),
                                    mean_skm=mean_Skm_in_time_in_one_instance
                                    / N_vertices_in_LCC,
                                    var_skm=M2_Skm_in_time_in_one_instance
                                    / (N_vertices_in_LCC**2)
                                    / max(1, processed - 1),
                                    mean_ikm=mean_Ikm_in_time_in_one_instance
                                    / N_vertices_in_LCC,
                                    var_ikm=M2_Ikm_in_time_in_one_instance
                                    / (N_vertices_in_LCC**2)
                                    / max(1, processed - 1),
                                    mean_SI_edges=mean_SI_edges_in_time_in_one_instance,
                                    var_SI_edges=(
                                        M2_SI_edges_in_time_in_one_instance
                                        / max(1, processed - 1)
                                    ),
                                    mean_S_times_SI_edges=mean_S_times_SI_edges_in_time_in_one_instance,
                                    cov_S_SI_edges=cov_S_SI_edges,
                                )

        except Exception as e:
            print(
                f"Parallel execution failed ({e}); serial fallback is disabled "
                "because it is not kept in sync with the parallel simulation path."
            )
            raise

        n_valid_graphs += 1
        i_instance += 1

    t_max_reached = np.asarray(t_max_reached)
    N_realizations = N_instances * N_processes_per_instance
    times_path = (
        curves_dir
        / f"times_check_N{N_vertices_full}_k{mean_degree_label}_{filename}.npz"
    )
    check_disk_space(hrcak, min_free_GB=5)
    np.savez_compressed(
        times_path,
        model_name=model_name,
        beta=beta,
        gamma=gamma,
        edge_rates=edge_rates,
        vertex_rates=vertex_rates,
        graph_model=graph_model,
        N_vertices_full=N_vertices_full,
        p_edges=p_edges,
        mean_degree_label=mean_degree_label,
        N_realizations=N_realizations,
        t_max=t_max_reached.max(),
        t_min=t_max_reached.min(),
        t_mean=t_max_reached.mean(),
        t_var=t_max_reached.var(),
        t_max_reached=t_max_reached,
    )
