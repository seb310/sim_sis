import numpy as np
import graph_tool.all as gt
from pathlib import Path
import time
import os
from concurrent.futures import ProcessPoolExecutor


# ============================================================
# worker globals
# ============================================================

_WORKER_N = None
_WORKER_V1 = None
_WORKER_V2 = None
_WORKER_DEG = None
_WORKER_SHELL_N_NODES = None
_WORKER_MATCHED_CURVE_TIME = None
_WORKER_S_STATE = None
_WORKER_I_STATE = None


def init_worker(
    N,
    v1,
    v2,
    deg,
    shell_n_nodes,
    matched_curve_time,
    S_state,
    I_state,
):
    global _WORKER_N
    global _WORKER_V1
    global _WORKER_V2
    global _WORKER_DEG
    global _WORKER_SHELL_N_NODES
    global _WORKER_MATCHED_CURVE_TIME
    global _WORKER_S_STATE
    global _WORKER_I_STATE

    _WORKER_N = N
    _WORKER_V1 = v1
    _WORKER_V2 = v2
    _WORKER_DEG = deg
    _WORKER_SHELL_N_NODES = shell_n_nodes
    _WORKER_MATCHED_CURVE_TIME = matched_curve_time
    _WORKER_S_STATE = S_state
    _WORKER_I_STATE = I_state


def compute_one_full_process(full_process_path):
    """
    Loads one full_process file, selects the last raw snapshot
    with raw_time <= matched_curve_time, and computes:

        S_count
        SshellnSI_sum

    Returns one result for one realization/process.
    """

    N = _WORKER_N
    v1 = _WORKER_V1
    v2 = _WORKER_V2
    deg = _WORKER_DEG
    shell_n_nodes = _WORKER_SHELL_N_NODES
    matched_curve_time = _WORKER_MATCHED_CURVE_TIME
    S_state = _WORKER_S_STATE
    I_state = _WORKER_I_STATE

    with np.load(full_process_path, allow_pickle=False) as process_data:
        raw_times = process_data["raw_times"]
        raw_vertex_states = process_data["raw_vertex_states"]

        row_index = int(
            np.searchsorted(raw_times, matched_curve_time, side="right") - 1
        )

        if row_index < 0:
            return {
                "loaded": False,
                "path": str(full_process_path),
            }

        snapshot_time = float(raw_times[row_index])
        snapshot_states = raw_vertex_states[row_index].copy()

    # ------------------------------------------------------------
    # S count and S indicator
    # ------------------------------------------------------------

    S_indicator = (snapshot_states == S_state).astype(np.int8)
    S_count = int(np.sum(S_indicator))

    # ------------------------------------------------------------
    # infected-neighbor count for every node
    # ------------------------------------------------------------

    infected = snapshot_states == I_state

    Inbr = (
        np.bincount(v1[infected[v2]], minlength=N)
        + np.bincount(v2[infected[v1]], minlength=N)
    ).astype(np.int64)

    # ------------------------------------------------------------
    # summed SshellnSI for this snapshot
    #
    # sum over S nodes a
    # sum over d at distance exactly shell_n from a:
    #
    # if d is I: add deg[d] - Inbr[d]
    # if d is S: add Inbr[d]
    # ------------------------------------------------------------

    # ------------------------------------------------------------
    # shell contribution for every possible center node
    #
    # shellnSI_per_node[a] = shell contribution around node a,
    # whether node a itself is S or I
    #
    # SshellnSI_per_node[a] = same contribution, but only if a is S;
    # otherwise 0
    # ------------------------------------------------------------

    shellnSI_per_node = np.zeros(N, dtype=np.int64)

    for a in range(N):
        d_nodes = shell_n_nodes[a]

        if d_nodes.size == 0:
            continue

        d_states = snapshot_states[d_nodes]

        I_d = d_states == I_state
        S_d = d_states == S_state

        total_a = (
            np.sum(deg[d_nodes[I_d]] - Inbr[d_nodes[I_d]])
            + np.sum(Inbr[d_nodes[S_d]])
        )

        shellnSI_per_node[a] = int(total_a)

    # Actual snapshot-level S * shell contribution.
    # This is zero when the center node is I.
    SshellnSI_per_node = S_indicator.astype(np.int64) * shellnSI_per_node

    SshellnSI_sum = int(np.sum(SshellnSI_per_node))

    return {
        "loaded": True,
        "path": str(full_process_path),
        "snapshot_time": snapshot_time,
        "S_count": S_count,
        "S_indicator": S_indicator,
        "SshellnSI_sum": SshellnSI_sum,
        "SshellnSI_per_node": SshellnSI_per_node,
        "shellnSI_per_node": shellnSI_per_node,
    }

def build_shell_n_nodes(N, neighbors, shell_n, dtype=np.int32):
    """
    shell_n_nodes[a] = array of nodes at graph distance exactly shell_n from node a
    """

    shell_n_nodes = []

    for a in range(N):
        visited = set([a])
        current_shell = set([a])

        for _ in range(shell_n):
            next_shell = set()

            for u in current_shell:
                next_shell.update(neighbors[u])

            next_shell.difference_update(visited)

            visited.update(next_shell)
            current_shell = next_shell

        shell_n_nodes.append(np.fromiter(current_shell, dtype=dtype))

    return shell_n_nodes


def main():

    t0 = time.time()

    TEST = 0

    # ============================================================
    # choose files / dirs
    # ============================================================

    simID = "SIsimUNDIRECTED20260604163133"  # N = 1000

    # simID = "SIsimUNDIRECTED20260604143341"  # N = 100
    # simID = "SIsimUNDIRECTED20260604123046"  # N = 10

    base_dir = Path(
        f"/home/lnf/Desktop/00_sim_SI/{simID}"
    )

    graphs_dir = base_dir / "Graphs"
    full_process_dir = base_dir / "FullProcess"
    curves_dir = base_dir / "Curves"

    INSTANCE_NUMBER = 0
    INSTANCE_TAG = f"instanceNo{INSTANCE_NUMBER:04d}"

    N_processes = 1000
    N_PROCESS_TAG = f"Nprocesses{N_processes}"

    approx_time = 0.3
    shell_n = 3

    S_state = 0
    I_state = 1

    num_workers = 15

    # ============================================================
    # choose graph file
    # ============================================================

    graph_paths = sorted(graphs_dir.glob(f"graph_*_{INSTANCE_TAG}_*.npz"))

    if len(graph_paths) == 0:
        raise FileNotFoundError(
            f"No graph file found for {INSTANCE_TAG} in {graphs_dir}"
        )

    if len(graph_paths) > 1:
        raise RuntimeError(
            f"More than one graph file found for {INSTANCE_TAG}:\n"
            + "\n".join(str(p) for p in graph_paths)
        )

    graph_path = graph_paths[0]

    print(f"Using graph:\n{graph_path}")

    if INSTANCE_TAG not in graph_path.name:
        raise RuntimeError(
            f"Selected graph does not match requested instance {INSTANCE_TAG}:\n{graph_path}"
        )

    # ============================================================
    # load graph
    # ============================================================

    with np.load(graph_path, allow_pickle=False) as graph_data:
        N = int(graph_data["N_vertices_in_LCC"])

        v1 = graph_data["v1_sorted"].astype(np.int64, copy=False)
        v2 = graph_data["v2_sorted_by_v1"].astype(np.int64, copy=False)

    g = gt.Graph(directed=False)
    g.add_vertex(N)

    edges = np.column_stack((v1, v2))
    g.add_edge_list(edges)

    # ============================================================
    # degree of each node
    # ============================================================

    deg = (
        np.bincount(v1, minlength=N)
        + np.bincount(v2, minlength=N)
    ).astype(np.int64)

    # ============================================================
    # neighbor list of each node
    # ============================================================

    t1 = time.time()

    neighbors = [[] for _ in range(N)]

    for u, v in zip(v1, v2):
        neighbors[u].append(v)
        neighbors[v].append(u)

    neighbors = [np.asarray(x, dtype=np.int64) for x in neighbors]

    # ============================================================
    # shell-n nodes of each node
    # ============================================================

    shell_n_nodes = build_shell_n_nodes(
        N=N,
        neighbors=neighbors,
        shell_n=shell_n,
        dtype=np.int32,
    )

    t2 = time.time()

    print(
        f"Time to compute shell-{shell_n} nodes for all N = {N} nodes:",
        t2 - t1,
        "seconds",
    )

    # ============================================================
    # choose full_process files for this instance
    # then keep only first N_processes
    # ============================================================

    all_full_process_paths = sorted(full_process_dir.glob("full_process_*.npz"))

    print(f"Found {len(all_full_process_paths)} total full_process files.")

    full_process_paths_all_instance = [
        p for p in all_full_process_paths
        if INSTANCE_TAG in p.name
    ]

    if len(full_process_paths_all_instance) == 0:
        print("\nFirst few files actually found in FullProcess:")
        for p in all_full_process_paths[:20]:
            print(" ", p.name)

        raise FileNotFoundError(
            f"No full_process files found containing {INSTANCE_TAG} in {full_process_dir}"
        )

    if len(full_process_paths_all_instance) < N_processes:
        raise ValueError(
            f"Wanted N_processes = {N_processes}, "
            f"but only found {len(full_process_paths_all_instance)} files for {INSTANCE_TAG}"
        )

    full_process_paths = full_process_paths_all_instance[:N_processes]

    print(
        f"Loading first {len(full_process_paths)} full_process files for "
        f"{INSTANCE_TAG}, matching curve tag {N_PROCESS_TAG}."
    )

    for p in full_process_paths:
        if INSTANCE_TAG not in p.name:
            raise RuntimeError(f"Wrong instance slipped through: {p}")

    # ============================================================
    # choose curve file by instance number and Nprocesses tag
    # ============================================================

    curve_paths = sorted(
        p for p in curves_dir.glob("curves_*.npz")
        if INSTANCE_TAG in p.name
        and N_PROCESS_TAG in p.name
    )

    if len(curve_paths) == 0:
        print("\nCurve files actually found:")
        for p in sorted(curves_dir.glob("curves_*.npz")):
            print(" ", p.name)

        raise FileNotFoundError(
            f"No curve file found containing both {INSTANCE_TAG} "
            f"and {N_PROCESS_TAG} in {curves_dir}"
        )

    if len(curve_paths) > 1:
        raise RuntimeError(
            f"More than one curve file found for {INSTANCE_TAG}, {N_PROCESS_TAG}:\n"
            + "\n".join(str(p) for p in curve_paths)
        )

    curve_path = curve_paths[0]

    print(f"Using curve file:\n{curve_path}")

    # ============================================================
    # first match approx_time to an actual curve time
    # ============================================================

    with np.load(curve_path, allow_pickle=False) as curve_data:
        curve_time_grid = curve_data["time_grid"]

        curve_idx = int(np.argmin(np.abs(curve_time_grid - approx_time)))
        matched_curve_time = float(curve_time_grid[curve_idx])

        curve_mean_s = float(curve_data["mean_fractions"][curve_idx, S_state])
        curve_var_s = float(curve_data["var_fractions"][curve_idx, S_state])

    print("\nMatched curve time")
    print("------------------")
    print(f"approx_time          = {approx_time}")
    print(f"curve_idx            = {curve_idx}")
    print(f"matched_curve_time   = {matched_curve_time}")
    print(f"curve mean_S         = {curve_mean_s * N}")
    print(f"curve var_S          = {curve_var_s * N**2}")

    # ============================================================
    # parallel load snapshots and compute SshellnSI
    # ============================================================

    num_workers = min(num_workers, os.cpu_count() or 1, len(full_process_paths))

    print(
        f"\nParallel computation using {num_workers} workers "
        f"for {len(full_process_paths)} full_process files."
    )

    t_parallel_start = time.time()

    chunksize = max(1, len(full_process_paths) // (4 * num_workers))

    results = []

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=init_worker,
        initargs=(
            N,
            v1,
            v2,
            deg,
            shell_n_nodes,
            matched_curve_time,
            S_state,
            I_state,
        ),
    ) as executor:

        for result in executor.map(
            compute_one_full_process,
            full_process_paths,
            chunksize=chunksize,
        ):
            results.append(result)

    t_parallel_end = time.time()

    print(
        "Parallel snapshot + SshellnSI computation time =",
        t_parallel_end - t_parallel_start,
        "seconds",
    )

    # ============================================================
    # collect loaded results
    # ============================================================

    loaded_results = [
        r for r in results
        if r["loaded"]
    ]

    skipped_before_first_time = len(results) - len(loaded_results)

    if len(loaded_results) == 0:
        raise RuntimeError(
            "No snapshots were loaded. matched_curve_time is before the first raw time in all processes."
        )

    snapshot_times = np.asarray(
        [r["snapshot_time"] for r in loaded_results],
        dtype=np.float64,
    )

    S_per_snapshot = np.asarray(
        [r["S_count"] for r in loaded_results],
        dtype=np.int64,
    )

    SshellnSI_sum_per_snapshot = np.asarray(
        [r["SshellnSI_sum"] for r in loaded_results],
        dtype=np.int64,
    )

    N_processes_loaded = len(loaded_results)

    # ------------------------------------------------------------
    # Per-node averages over loaded processes
    # ------------------------------------------------------------

    S_processes = np.zeros(N, dtype=np.int64)
    SshellnSI_per_node_sum = np.zeros(N, dtype=np.int64)
    shellnSI_per_node_sum = np.zeros(N, dtype=np.int64)

    for r in loaded_results:
        S_processes += r["S_indicator"]
        SshellnSI_per_node_sum += r["SshellnSI_per_node"]
        shellnSI_per_node_sum += r["shellnSI_per_node"]

    # X[i] = fraction of processes where vertex i was S
    X = S_processes / N_processes_loaded

    # Y[i] = average actual S * shell contribution
    # This already includes the condition that vertex i is S.
    Y = SshellnSI_per_node_sum / N_processes_loaded

    # Z[i] = average shell contribution, regardless of whether vertex i is S or I
    Z = shellnSI_per_node_sum / N_processes_loaded

    # Actual averaged quantity
    SshellnSI_mean_from_nodes = np.sum(Y)

    # Factorized quantity: average S times average shell contribution
    factorized_S_shellnSI = np.sum(X * Z)


    # Optional, if you still want Python lists:
    X_list = X.tolist()
    Y_list = Y.tolist()
    Z_list = Z.tolist()

    print("\nLoaded snapshots matched under curve time")
    print("----------------------------------------")
    print(f"Loaded {N_processes_loaded} snapshots.")
    print(
        f"Skipped {skipped_before_first_time} processes because "
        f"matched_curve_time was before their first time."
    )

    print(f"matched_curve_time = {matched_curve_time}")

    # ============================================================
    # mean and variance of S and s from matched snapshots
    #
    # ddof=0 should match usual saved curve population variance
    # ============================================================

    mean_S_from_snapshots = np.mean(S_per_snapshot)
    var_S_from_snapshots = np.var(S_per_snapshot, ddof=1)

    print("\nSnapshot statistics at last raw time <= matched curve time")
    print("----------------------------------------------------------")
    print(f"mean_S_from_snapshots = {mean_S_from_snapshots}")
    print(f"var_S_from_snapshots  = {var_S_from_snapshots}")


    # ============================================================
    # curve comparison
    # ============================================================

    curve_mean_S = curve_mean_s * N
    curve_var_S = curve_var_s * N**2

    print("\nmean_S and var_S comparison between sim snapshot calc and saved sim curves")
    print("--------------------------------------")
    print(
        f"(curve_mean_s*N - mean_S_from_snapshots)/mean_S_from_snapshots = "
        f"{(curve_mean_S - mean_S_from_snapshots) / mean_S_from_snapshots:.18e}"
    )
    print(
        f"(curve_var_s*N**2 - var_S_from_snapshots)/var_S_from_snapshots = "
        f"{(curve_var_S - var_S_from_snapshots) / var_S_from_snapshots:.18e}"
    )

    # ============================================================
    # mean and variance of summed SshellnSI
    # ============================================================

    mean_SshellnSI = np.mean(SshellnSI_sum_per_snapshot)
    var_SshellnSI = np.var(SshellnSI_sum_per_snapshot, ddof=1)

    print("\nSshellnSI comparison between <S[SI]>_nth_shell and <S><[SI]>_nth_shell")
    print(f"shell_n = {shell_n}, N_vertices = {N}, N_processes = {N_processes_loaded}, N_realizations = 1")
    print("--------------------")

    print("SshellnSI_mean_from_nodes =", SshellnSI_mean_from_nodes)
    print("factorized_S_shellnSI     =", factorized_S_shellnSI)

    print(
    "mean_SshellnSI - factorized_S_shellnSI =",
    mean_SshellnSI - factorized_S_shellnSI
    )

    print(
    "(mean_SshellnSI - factorized_S_shellnSI) / factorized_S_shellnSI =",
    (mean_SshellnSI - factorized_S_shellnSI) / factorized_S_shellnSI
    )

    # ============================================================
    # optional test graph draw
    # ============================================================

    if TEST == 1:
        print("\n" + "=" * 80)
        print("TEST OUTPUT")
        print("=" * 80)

        print("\nGraph edge list (v1, v2):")
        print("-" * 80)

        edge_list = np.column_stack((v1, v2))

        for e, (u, v) in enumerate(edge_list):
            print(f"edge {e:3d}: {u:3d} -- {v:3d}")

        pos = gt.sfdp_layout(g)

        vtext = g.new_vertex_property("string")

        for i in range(N):
            v = g.vertex(i)
            vtext[v] = str(i)

        gt.graph_draw(
            g,
            pos=pos,
            vertex_text=vtext,
            vertex_font_size=18,
            vertex_size=40,
            edge_pen_width=2,
            output_size=(800, 800),
            output=None,
        )

    t3 = time.time()

    print("\nFull execution time = ", t3 - t0)


if __name__ == "__main__":
    main()