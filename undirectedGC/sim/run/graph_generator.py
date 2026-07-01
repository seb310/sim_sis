import numpy as np
from pathlib import Path
from datetime import datetime

from graph_un import (
    generate_undirected_poisson_graph,
    take_largest_connected_component,
)


def generate_poisson_graphs_only(
    N_instances,
    N_vertices_full,
    graphs_dir,
    filename,
    poisson_lam=5,
    poisson_kmin=3,
    poisson_kmax=20,
    poisson_n_iter=100,
):
    graphs_dir = Path(graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    n_valid_graphs = 0

    p_edges = poisson_lam / (N_vertices_full - 1)

    while n_valid_graphs < N_instances:

        # -------------------------------
        # generate full poisson graph
        # -------------------------------
        v1_full, v2_full = generate_undirected_poisson_graph(
            N_vertices=N_vertices_full,
            lam=poisson_lam,
            kmin=poisson_kmin,
            kmax=poisson_kmax,
            n_iter=poisson_n_iter
        )

        # -------------------------------
        # take LCC
        # -------------------------------
        N_vertices_in_LCC, v1_sorted, v2_sorted_by_v1 = take_largest_connected_component(
            N_vertices_full,
            v1_full,
            v2_full
        )

        if N_vertices_in_LCC == 0:
            continue

        # -------------------------------
        # compute N_2edges, same as simulation
        # -------------------------------
        deg = np.zeros(N_vertices_in_LCC, dtype=np.int64)

        np.add.at(deg, v1_sorted, 1)
        np.add.at(deg, v2_sorted_by_v1, 1)

        N_2edges = np.sum(deg * (deg - 1) // 2)

        # -------------------------------
        # save same stuff as simulation
        # -------------------------------
        graph_path = graphs_dir / (
            f"graph_ER_undirected_instanceNo{n_valid_graphs:04d}"
            f"_N{N_vertices_full}"
            f"_Nconnected{N_vertices_in_LCC}"
            f"_k{p_edges * (N_vertices_full - 1)}"
            f"_{filename}.npz"
        )

        np.savez_compressed(
            graph_path,
            instance_number=n_valid_graphs,
            N_vertices_full=N_vertices_full,
            p_edges=p_edges,
            N_vertices_in_LCC=N_vertices_in_LCC,
            N_2edges=N_2edges,
            v1_sorted=v1_sorted,
            v2_sorted_by_v1=v2_sorted_by_v1
        )

        #print(f"Saved graph {n_valid_graphs}: {graph_path}")

        n_valid_graphs += 1


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    sim_ID = "GRAPHSONLY_" + datetime.now().strftime("%Y%m%d%H%M%S")

    N_instances = 1000

    Nv = "1000"
    lam = "5"
    poisson_kmin=3
    poisson_kmax=20

    N_vertices_full = int(Nv)

    graphs_dir = Path(
        f"/home/lnf/Desktop/00_Graphs_Poisson/{sim_ID}/N{Nv}_lambda{lam}_kmin{poisson_kmin}_kmax{poisson_kmax}/Graphs"
    )

    generate_poisson_graphs_only(
        N_instances=N_instances,
        N_vertices_full=N_vertices_full,
        graphs_dir=graphs_dir,
        filename=sim_ID,

        poisson_lam=float(lam),
        poisson_kmin=poisson_kmin,
        poisson_kmax=poisson_kmax,
        poisson_n_iter=100,
    )