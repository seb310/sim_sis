################# current

import numpy as np
import time

##########
# IMPORT #
##########

from graph_undirected import *
from step_undirected import *
from time_grid import *
from sim_unit_undirected_graph_loader import *
#from sim_unit_random_regular import * # this is the only difference in code from the ER version, the rest is the same

########
# PATH #
########

from pathlib import Path
from datetime import datetime

whole_start = time.perf_counter()

hrcak = Path("/home/lnf/Desktop")

today_str = datetime.now().strftime("%Y%m%d%H%M%S")
filename = f"SIsimUNDIRECTED{today_str}"
base_outdir = hrcak /f"00_sim_SI" / filename


################
# PARAMETERS 1 #
################

CHUNK_SIZE = 10

fractions_initial = np.array([0.1])

multiplier = 1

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

graph_model = "loaded"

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
    f"seeded with probability {fractions_initial[0]} "
    f"(multiplier = {multiplier} => {multiplier*N_v[0]} processes per instance)"
    f"\nGraphs loaded from: {source_graphs_dir}"
    f"\nOutput directory: {base_outdir}\n"
)


################
# PARAMETERS 2 #
################

n_states = 2

n_edge_types = n_states * (n_states + 1) // 2

edge_rates=np.array([-1.0,  1.0, -1.0]) # must be a NumPy array
allowed_edges, inv_edge_rates = prep_rates(edge_rates)

if n_edge_types != len(edge_rates):
    print(f"Warning: n_edge_types = {n_edge_types} does not match length of edge_rates = {len(edge_rates)}. Check parameters.")

vertex_rates = np.array([-1.0, -1.0]) # must be a NumPy array
allowed_vertices, inv_vertex_rates = prep_rates(vertex_rates) # inv_rates = 1/rates, for the rnd exp generator
######################################################################################
# LOOP
######################################################################################


for N_vertices_full in N_v:

    for k in ks:

        if k<=N_vertices_full:

            p_edges = k / (N_vertices_full - 1)

            N_processes_per_instance = multiplier*N_vertices_full

            T_max, N_time_bins, time_grid = make_time_grid(N_vertices_full, k, edge_rates[1], 7, 5)

            stability_checker = [N_vertices_full * i for i in range(1, multiplier+1)]

            spec_outdir = base_outdir / f"N{N_vertices_full}_k{k}"

            graphs_dir = spec_outdir / "Graphs"
            curves_dir = spec_outdir / "Curves"
            

            graphs_dir.mkdir(parents=True, exist_ok=True)
            curves_dir.mkdir(parents=True, exist_ok=True)
            


            start = time.perf_counter()

            # Run instances in parallel across CPU cores (keeps PC usable by default)
            num_workers = 15 #None  # set to an int to override, else uses cpu_count() - 1
            nice_level = 10     # niceness for worker processes (higher = lower priority)
            run_sim(N_instances,N_processes_per_instance,N_vertices_full,p_edges,n_states,n_edge_types,fractions_initial,
                                allowed_edges,inv_edge_rates,allowed_vertices,inv_vertex_rates,
                                time_grid,N_time_bins,T_max,
                                filename,graphs_dir,curves_dir,hrcak,
                                stability_checker, num_workers=num_workers,
                                nice_level=nice_level, chunk_size=CHUNK_SIZE,
                     graph_load_paths=graph_load_paths,
                     graph_model=graph_model,
                     poisson_lam=poisson_lam,
                     poisson_kmin=poisson_kmin,
                     poisson_kmax=poisson_kmax,
                     poisson_n_iter=poisson_n_iter )

            N_realizations = N_instances*N_processes_per_instance

            end = time.perf_counter()
            elapsed_time = end - start
            # print(f"N_vertices (not necesarrily connected) = {N_vertices_full}, p_edges = {p_edges} (<k_in/out> = {(N_vertices_full-1)*p_edges})\n{N_instances} instances, {N_realizations} realizations ({N_processes_per_instance} per instance)\nElapsed time: {elapsed_time:.6f} seconds (wall-clock)\n{elapsed_time/N_realizations:.6f} seconds per realization")


whole_end = time.perf_counter()
print("execution time =", whole_end - whole_start)

