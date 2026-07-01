import numpy as np
import graph_tool.all as gt
from pathlib import Path
import time

t0 = time.time()

TEST = 0

# ============================================================
# choose files / dirs
# ============================================================

simID = "SIsimUNDIRECTED20260604163133" # N = 1000

#simID = "SIsimUNDIRECTED20260604143341" # N = 100

#simID = "SIsimUNDIRECTED20260604123046" # N = 10

base_dir = Path(
    f"/home/lnf/Desktop/00_sim_SI/{simID}"
)

graphs_dir = base_dir / "Graphs"
full_process_dir = base_dir / "FullProcess"

INSTANCE_NUMBER = 0
INSTANCE_TAG = f"instanceNo{INSTANCE_NUMBER:04d}"

N_processes = 1000
N_PROCESS_TAG = f"Nprocesses{N_processes}"

# Pick only the graph with this instance number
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
# parameters
# ============================================================

approx_time = 0.3
shell_n = 3

# ============================================================
# state indices
# ============================================================

S_state = 0
I_state = 1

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
#
# shell_n_nodes[a] = nodes at graph distance exactly shell_n from a
# ============================================================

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

shell_n_nodes = build_shell_n_nodes(
    N=N,
    neighbors=neighbors,
    shell_n=shell_n,
    dtype=np.int32,
)

t2 = time.time()

print(f"Time to compute shell-{shell_n} nodes for all N = {N} nodes:", t2 - t1, "seconds")

# ============================================================
# load all available processes
# ============================================================

# ============================================================
# load only processes from the requested instance
# ============================================================

all_full_process_paths = sorted(full_process_dir.glob("full_process_*.npz"))

print(f"Found {len(all_full_process_paths)} total full_process files.")

# filter by instance number appearing anywhere in the filename
full_process_paths = [
    p for p in all_full_process_paths
    if INSTANCE_TAG in p.name
]

if len(full_process_paths) == 0:
    print("\nFirst few files actually found in FullProcess:")
    for p in all_full_process_paths[:20]:
        print(" ", p.name)

    raise FileNotFoundError(
        f"No full_process files found containing {INSTANCE_TAG} in {full_process_dir}"
    )

print(f"Found {len(full_process_paths)} full process files for {INSTANCE_TAG}.")

for p in full_process_paths:
    if INSTANCE_TAG not in p.name:
        raise RuntimeError(f"Wrong instance slipped through: {p}")

# ============================================================
# first match approx_time to an actual curve time
# then use that curve time to load snapshots from full_process
# ============================================================

# ============================================================
# choose curve file by instance number and Nprocesses tag
# ============================================================

curves_dir = base_dir / "Curves"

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

with np.load(curve_path, allow_pickle=False) as curve_data:
    curve_time_grid = curve_data["time_grid"]

    # closest actual simulation-curve time to approx_time
    curve_idx = int(np.argmin(np.abs(curve_time_grid - approx_time)))
    matched_curve_time = float(curve_time_grid[curve_idx])

    curve_mean_s = curve_data["mean_fractions"][curve_idx, S_state]
    curve_var_s = curve_data["var_fractions"][curve_idx, S_state]

print("\nMatched curve time")
print("------------------")
print(f"approx_time          = {approx_time}")
print(f"curve_idx            = {curve_idx}")
print(f"matched_curve_time   = {matched_curve_time}")
print(f"curve mean_s         = {curve_mean_s}")
print(f"curve var_s          = {curve_var_s}")


# ============================================================
# load last snapshot before matched_curve_time for each process
# ============================================================

snapshot_times = []
snapshot_states_all = []
snapshot_paths = []

skipped_before_first_time = 0

for full_process_path in full_process_paths:
    with np.load(full_process_path, allow_pickle=False) as process_data:
        raw_times = process_data["raw_times"]
        raw_vertex_states = process_data["raw_vertex_states"]

        # last raw process time with raw_times[row_index] <= matched_curve_time
        row_index = int(np.searchsorted(raw_times, matched_curve_time, side="right") - 1)

        if row_index < 0:
            skipped_before_first_time += 1
            continue

        snapshot_time = raw_times[row_index]
        snapshot_states = raw_vertex_states[row_index]

        snapshot_times.append(snapshot_time)
        snapshot_states_all.append(snapshot_states.copy())
        snapshot_paths.append(full_process_path)

snapshot_times = np.asarray(snapshot_times)
snapshot_states_all = np.asarray(snapshot_states_all)

print("\nLoaded snapshots matched under curve time")
print("----------------------------------------")
print(f"Loaded {len(snapshot_states_all)} snapshots.")
print(f"Skipped {skipped_before_first_time} processes because matched_curve_time was before their first time.")

print(f"matched_curve_time = {matched_curve_time}")

# ============================================================
# mean and variance of S and s from these matched snapshots
# ============================================================

N_processes_loaded = snapshot_states_all.shape[0]

S_per_snapshot = np.sum(
    snapshot_states_all == S_state,
    axis=1,
    dtype=np.int64,
)

s_per_snapshot = S_per_snapshot / N

mean_S_from_snapshots = np.mean(S_per_snapshot)
var_S_from_snapshots = np.var(S_per_snapshot, ddof=1)

mean_s_from_snapshots = np.mean(s_per_snapshot)
var_s_from_snapshots = np.var(s_per_snapshot, ddof=1)

print("\nSnapshot statistics at last raw time <= matched curve time")
print("----------------------------------------------------------")
print(f"mean_S_from_snapshots = {mean_S_from_snapshots}")
print(f"var_S_from_snapshots  = {var_S_from_snapshots}")

print("\nComparison")
print("--------------------------------------")
print(f"(curve_mean_s*N-mean_S_from_snapshots)/mean_S_from_snapshots = {(curve_mean_s*N-mean_S_from_snapshots)/mean_S_from_snapshots:.18e}")
print(f"(curve_var_s*N-var_S_from_snapshots)/var_S_from_snapshots = {(curve_var_s*N**2-var_S_from_snapshots)/var_S_from_snapshots:.18e}")


# # ============================================================
# # infected-neighbor count for each node in each selected snapshot
# # ============================================================

N_processes_loaded = snapshot_states_all.shape[0]

Inbr_all_snapshots = np.zeros((N_processes_loaded, N), dtype=np.int64)

for p in range(N_processes_loaded):
    snapshot_states = snapshot_states_all[p]

    infected = snapshot_states == I_state

    Inbr = (
        np.bincount(v1[infected[v2]], minlength=N)
        + np.bincount(v2[infected[v1]], minlength=N)
    ).astype(np.int32)

    Inbr_all_snapshots[p] = Inbr

# ============================================================
# Sshell3SI for each selected snapshot
#
# Sshell3SI_all_snapshots[p, a]
#
# if node a is not S:
#     0
#
# if node a is S:
#     sum over nodes d exactly 3 edges away from a:
#         if d is I: add deg[d] - Inbr[d]
#         if d is S: add Inbr[d]
# ============================================================

SshellnSI_all_snapshots = np.zeros((N_processes_loaded, N), dtype=np.int64)

for p in range(N_processes_loaded):

    snapshot_states = snapshot_states_all[p]
    Inbr = Inbr_all_snapshots[p]

    Sshell3SI = np.zeros(N, dtype=np.int64)

    for a in range(N):

        # If a is not S, leave Sshell3SI[a] = 0
        if snapshot_states[a] != S_state:
            continue

        # Nodes exactly 3 edges away from a
        d_nodes = shell_n_nodes[a]

        for d in d_nodes:
            k = deg[d]
            m = Inbr[d]

            if snapshot_states[d] == I_state:
                Sshell3SI[a] += k - m
            elif snapshot_states[d] == S_state:
                Sshell3SI[a] += m

    SshellnSI_all_snapshots[p] = Sshell3SI



SshellnSI_sum_per_snapshot = np.sum(
    SshellnSI_all_snapshots,
    axis=1,
    dtype=np.int32,
)




mean_SshellnSI = np.mean(SshellnSI_sum_per_snapshot)
print(f"mean_SshellnSI for shell_n = {shell_n} and N = {N}:", mean_SshellnSI)


var_SshellnSI = np.var(SshellnSI_sum_per_snapshot, ddof=1)
print(f"var_SshellnSI for shell_n = {shell_n} and N = {N}:", var_SshellnSI)




########################################################################
########################################################################
########################### TESTS ######################################
########################################################################
########################################################################


# ============================================================
# TEST printout
# ============================================================

if TEST == 1:
    print("\n" + "=" * 80)
    print("TEST OUTPUT")
    print("=" * 80)

    # ------------------------------------------------------------
    # print graph edge list
    # ------------------------------------------------------------

    print("\nGraph edge list (v1, v2):")
    print("-" * 80)

    edge_list = np.column_stack((v1, v2))

    for e, (u, v) in enumerate(edge_list):
        print(f"edge {e:3d}: {u:3d} -- {v:3d}")

    # ------------------------------------------------------------
    # print selected snapshots and Sshell3SI
    # ------------------------------------------------------------

    print("\n" + "-" * 80)
    print("Snapshot states and Sshell3SI")
    print("-" * 80)

    # for small tests you can print all;
    # for many processes, this avoids insane output
    N_test_processes_to_print = min(N_processes_loaded, 10)

    vertex_line = "vertex:        " + " ".join(f"{i:4d}" for i in range(N))
    print(vertex_line)

    for p in range(N_test_processes_to_print):
        snapshot_states = snapshot_states_all[p]
        SshellnSI = SshellnSI_all_snapshots[p]

        state_labels = np.where(snapshot_states == S_state, "S", "I")

        print("\n" + f"process p = {p}")
        print(f"snapshot time = {snapshot_times[p]}")

        state_line = "state:         " + " ".join(f"{x:>4s}" for x in state_labels)
        shell_line = "Sshell3SI:     " + " ".join(f"{x:4d}" for x in Sshell3SI)

        print(state_line)
        print(shell_line)

    if N_processes_loaded > N_test_processes_to_print:
        print(
            f"\nOnly printed first {N_test_processes_to_print} "
            f"of {N_processes_loaded} loaded snapshots."
        )

# ============================================================
# show bare graph
# ============================================================

if TEST == 1:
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

print("Full time = ", t3-t0)