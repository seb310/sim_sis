import numpy as np
import time

########
# PATH #
########

from pathlib import Path
from datetime import datetime

# ================================================================================
# ================================================================================

source_graphs_dir = Path(
    "/home/lnf/Desktop/SHAREDsimSIundirected/undirectedGC/sim/analyze/Graph"
)

graph_load_paths = sorted(source_graphs_dir.glob("graph*.npz"))

if len(graph_load_paths) == 0:
    raise FileNotFoundError(f"No graph .npz files found in {source_graphs_dir}")

# ------------------------------------------------------------
# Load parameters from the saved graph files
# ------------------------------------------------------------

with np.load(graph_load_paths[0], allow_pickle=False) as graph_data:
    N_vertices_full = int(graph_data["N_vertices_full"])
    p_edges_loaded = float(graph_data["p_edges"])
    N_vertices_in_LCC_first = int(graph_data["N_vertices_in_LCC"])

    v1_first = graph_data["v1_sorted"].astype(np.int64, copy=False)
    v2_first = graph_data["v2_sorted_by_v1"].astype(np.int64, copy=False)

    graph_keys = set(graph_data.files)

    # If the graph file explicitly saved these, use them.
    # Otherwise infer what we can.
    poisson_lam = (
        float(graph_data["poisson_lam"])
        if "poisson_lam" in graph_keys
        else p_edges_loaded * (N_vertices_full - 1)
    )

    poisson_kmin = (
        int(graph_data["poisson_kmin"])
        if "poisson_kmin" in graph_keys
        else None
    )

    poisson_kmax = (
        int(graph_data["poisson_kmax"])
        if "poisson_kmax" in graph_keys
        else None
    )

    poisson_n_iter = (
        int(graph_data["poisson_n_iter"])
        if "poisson_n_iter" in graph_keys
        else None
    )

# If kmin/kmax were not saved, compute actual degree min/max of the first loaded graph
deg_first = np.zeros(N_vertices_in_LCC_first, dtype=np.int64)
np.add.at(deg_first, v1_first, 1)
np.add.at(deg_first, v2_first, 1)

if poisson_kmin is None:
    poisson_kmin = int(deg_first.min())

if poisson_kmax is None:
    poisson_kmax = int(deg_first.max())

# Make poisson_lam pretty if it is effectively an integer
if np.isclose(poisson_lam, round(poisson_lam)):
    poisson_lam = int(round(poisson_lam))

N_instances = len(graph_load_paths)
N_v = [N_vertices_full]
ks = [poisson_lam]

print(f"Loading graphs from:\n{source_graphs_dir}\n")

print(f"Found {len(graph_load_paths)} graphs to load.")
print("First few graph files:")
for p in graph_load_paths[:5]:
    print(" ", p)

print(
    f"\nRunning simulations with parameters: "
    f"{N_instances} instances, "
    f"{N_v} vertices, "
    f"poisson_lam = {poisson_lam}, "
    f"poisson_kmin = {poisson_kmin}, "
    f"poisson_kmax = {poisson_kmax}, "
    f"\nGraphs loaded from: {source_graphs_dir}\n"
)

whole_start = time.perf_counter()
