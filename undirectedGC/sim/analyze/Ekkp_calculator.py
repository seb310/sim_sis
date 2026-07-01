import numpy as np
import pandas as pd
from pathlib import Path


def compute_Ekk_for_one_graph(v1, v2, N_vertices, k_values=None, symmetric=True):
    """
    Count edges between degree-k and degree-k' nodes for one undirected graph.

    Parameters
    ----------
    v1, v2 : arrays
        Edge list arrays. Each edge is (v1[e], v2[e]).
    N_vertices : int
        Number of vertices in the graph/LCC.
    k_values : array-like or None
        Degree values to include. If None, uses 0,1,...,max_degree.
    symmetric : bool
        If True, Ekk[k,k'] = Ekk[k',k] for off-diagonal entries.

    Returns
    -------
    Ekk : array
        Matrix of edge counts between degree classes.
        If symmetric=True, off-diagonal entries are mirrored.
    k_values : array
        Degree labels corresponding to rows/columns of Ekk.
    deg : array
        Degree of each vertex.
    """

    v1 = np.asarray(v1, dtype=np.int64)
    v2 = np.asarray(v2, dtype=np.int64)

    # -------------------------------
    # compute degrees
    # -------------------------------
    deg = np.zeros(N_vertices, dtype=np.int64)

    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    if k_values is None:
        k_values = np.arange(deg.max() + 1, dtype=np.int64)
    else:
        k_values = np.asarray(k_values, dtype=np.int64)

    k_to_idx = {int(k): i for i, k in enumerate(k_values)}

    Ekk = np.zeros((len(k_values), len(k_values)), dtype=np.float64)

    # degrees at endpoints of every edge
    d1 = deg[v1]
    d2 = deg[v2]

    # -------------------------------
    # count degree-degree edges
    # -------------------------------
    for a, b in zip(d1, d2):

        if int(a) not in k_to_idx or int(b) not in k_to_idx:
            continue

        ia = k_to_idx[int(a)]
        ib = k_to_idx[int(b)]

        Ekk[ia, ib] += 1.0

        if symmetric and ia != ib:
            Ekk[ib, ia] += 1.0

    return Ekk, k_values, deg


def read_Ekk_over_graph_instances(
    graphs_dir,
    filename_tag="",
    k_values=None,
    tolerance_LCC=None,
    symmetric=True
):
    """
    Read graph files and compute average/variance of E_{k,k'} over graph instances.

    Parameters
    ----------
    graphs_dir : str or Path
        Directory containing saved graph .npz files.
    filename_tag : str
        Optional substring that must appear in the filename.
    k_values : array-like or None
        Degree values to include. If None, uses a common range 0,...,max_degree_over_all_graphs.
    tolerance_LCC : float or None
        Optional filtering by N_vertices_in_LCC around the median.
        Example: tolerance_LCC=0.03 keeps graphs within ±3% of median LCC size.
    symmetric : bool
        If True, returns symmetric Ekk matrices.

    Returns
    -------
    result : dict
        Contains mean_Ekk, var_Ekk, Ekk_all, k_values, n_instances, etc.
    """

    graphs_dir = Path(graphs_dir)

    files = sorted(graphs_dir.glob("graph*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No graph files found")

    # -------------------------------
    # load metadata first
    # -------------------------------
    meta = []

    for f in files:
        d = np.load(f)

        meta.append((
            f,
            int(d["instance_number"]),
            int(d["N_vertices_in_LCC"])
        ))

    files_selected = [x[0] for x in meta]
    instance_numbers = np.array([x[1] for x in meta], dtype=np.int64)
    nLCC_selected = np.array([x[2] for x in meta], dtype=np.int64)

    print("=" * 60)
    print(f"Graph files found: {len(files_selected)}")

    # -------------------------------
    # optional LCC filtering
    # -------------------------------
    if tolerance_LCC is not None:

        median_LCC = np.median(nLCC_selected)

        mask = (
            np.abs(nLCC_selected - median_LCC)
            <= tolerance_LCC * median_LCC
        )

        print(f"Median LCC before filtering: {median_LCC:.3f}")
        print(f"LCC tolerance: ±{100*tolerance_LCC:.2f}%")
        print(
            f"LCC accepted range: "
            f"[{(1-tolerance_LCC)*median_LCC:.3f}, "
            f"{(1+tolerance_LCC)*median_LCC:.3f}]"
        )
        print(f"Rejected graphs: {np.sum(~mask)}")
        print(f"Accepted graphs: {np.sum(mask)}")

        files_selected = [f for f, m in zip(files_selected, mask) if m]
        instance_numbers = instance_numbers[mask]
        nLCC_selected = nLCC_selected[mask]

        if len(files_selected) == 0:
            raise RuntimeError("No graph instances left after LCC filtering")

    # -------------------------------
    # if k_values not provided, find global max degree first
    # -------------------------------
    if k_values is None:

        max_deg_global = 0

        for f in files_selected:
            d = np.load(f)

            N_vertices = int(d["N_vertices_in_LCC"])
            v1 = d["v1_sorted"]
            v2 = d["v2_sorted_by_v1"]

            deg = np.zeros(N_vertices, dtype=np.int64)
            np.add.at(deg, v1, 1)
            np.add.at(deg, v2, 1)

            max_deg_global = max(max_deg_global, int(deg.max()))

        k_values = np.arange(1, max_deg_global + 1, dtype=np.int64)

    else:
        k_values = np.asarray(k_values, dtype=np.int64)

    # -------------------------------
    # compute Ekk for each graph
    # -------------------------------
    Ekk_list = []
    degree_count_list = []

    for f in files_selected:
        d = np.load(f)

        N_vertices = int(d["N_vertices_in_LCC"])
        v1 = d["v1_sorted"]
        v2 = d["v2_sorted_by_v1"]

        Ekk, k_values, deg = compute_Ekk_for_one_graph(
            v1=v1,
            v2=v2,
            N_vertices=N_vertices,
            k_values=k_values,
            symmetric=symmetric
        )

        Ekk_list.append(Ekk)

        degree_counts = np.array(
            [np.sum(deg == k) for k in k_values],
            dtype=np.float64
        )
        degree_count_list.append(degree_counts)

    Ekk_all = np.stack(Ekk_list, axis=0)
    degree_counts_all = np.stack(degree_count_list, axis=0)

    # -------------------------------
    # average and variance over graph instances
    # -------------------------------
    mean_Ekk = np.mean(Ekk_all, axis=0)

    if len(Ekk_all) > 1:
        var_Ekk = np.var(Ekk_all, axis=0, ddof=1)
        mean_degree_counts = np.mean(degree_counts_all, axis=0)
        var_degree_counts = np.var(degree_counts_all, axis=0, ddof=1)
    else:
        var_Ekk = np.zeros_like(mean_Ekk)
        mean_degree_counts = degree_counts_all[0]
        var_degree_counts = np.zeros_like(mean_degree_counts)

    print("=" * 60)
    print(f"Final number of graph instances: {len(Ekk_all)}")
    print(f"k_values: {k_values}")
    print("=" * 60)

    return {
        "k_values": k_values,

        "Ekk_all": Ekk_all,
        "mean_Ekk": mean_Ekk,
        "var_Ekk": var_Ekk,

        "degree_counts_all": degree_counts_all,
        "mean_degree_counts": mean_degree_counts,
        "var_degree_counts": var_degree_counts,

        "files_selected": files_selected,
        "instance_numbers": instance_numbers,
        "N_vertices_in_LCC": nLCC_selected,

        "n_instances": len(Ekk_all),
        "symmetric": symmetric,
    }


def Ekk_to_dataframe(Ekk, k_values):
    """
    Convert an Ekk matrix to a pandas DataFrame with degree labels.
    """

    return pd.DataFrame(
        Ekk,
        index=[f"k={k}" for k in k_values],
        columns=[f"k'={k}" for k in k_values]
    )


########################### CHECKER ############################

def check_one_graph_Ekk(
    graphs_dir,
    filename_tag="",
    graph_index=0,
    symmetric=True
):
    """
    Read one saved graph and print its E_{k,k'} matrix.
    """

    graphs_dir = Path(graphs_dir)

    files = sorted(graphs_dir.glob("graph*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No graph files found")

    if graph_index >= len(files):
        raise RuntimeError(
            f"graph_index={graph_index} is too large. "
            f"Only {len(files)} graph files found."
        )

    f = files[graph_index]

    print("=" * 60)
    print("Reading graph:")
    print(f)
    print("=" * 60)

    d = np.load(f)

    instance_number = int(d["instance_number"])
    N_vertices = int(d["N_vertices_in_LCC"])
    v1 = d["v1_sorted"]
    v2 = d["v2_sorted_by_v1"]

    print(f"instance_number = {instance_number}")
    print(f"N_vertices_in_LCC = {N_vertices}")
    print(f"N_edges = {len(v1)}")

    # -------------------------------
    # compute degrees
    # -------------------------------
    deg = np.zeros(N_vertices, dtype=np.int64)

    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    print(f"min degree = {deg.min()}")
    print(f"max degree = {deg.max()}")
    print(f"mean degree = {deg.mean():.6f}")

    # exclude k = 0
    k_values = np.arange(1, deg.max() + 1, dtype=np.int64)

    Ekk, k_values, deg = compute_Ekk_for_one_graph(
        v1=v1,
        v2=v2,
        N_vertices=N_vertices,
        k_values=k_values,
        symmetric=symmetric
    )

    Ekk_df = Ekk_to_dataframe(Ekk, k_values)

    print("\nEkk matrix:")
    print(Ekk_df)

    # -------------------------------
    # sanity checks
    # -------------------------------
    if symmetric:
        print("\nSanity checks:")
        print("Ekk is symmetric:", np.allclose(Ekk, Ekk.T))

        # With symmetric=True:
        # diagonal edges counted once,
        # off-diagonal edges appear twice in the full matrix.
        reconstructed_edges = (
            np.trace(Ekk)
            + np.sum(np.triu(Ekk, k=1))
        )

        print("Reconstructed number of edges from upper triangle =", reconstructed_edges)
        print("Actual number of edges =", len(v1))
        print("Difference =", reconstructed_edges - len(v1))

    else:
        print("\nSanity checks:")
        print("Total counted edges =", Ekk.sum())
        print("Actual number of edges =", len(v1))
        print("Difference =", Ekk.sum() - len(v1))

    return {
        "file": f,
        "instance_number": instance_number,
        "N_vertices": N_vertices,
        "N_edges": len(v1),
        "degree": deg,
        "k_values": k_values,
        "Ekk": Ekk,
        "Ekk_df": Ekk_df,
    }

def print_one_graph_edges(
    graphs_dir,
    filename_tag="",
    graph_index=0,
    max_edges=None,
    include_degrees=True
):
    """
    Read one saved graph and print its edge list as (v1, v2).

    Parameters
    ----------
    graphs_dir : str or Path
        Directory containing saved graph .npz files.
    filename_tag : str
        Optional substring that must appear in the filename.
    graph_index : int
        Which graph file to read after sorting.
    max_edges : int or None
        If None, print all edges.
        If int, print only the first max_edges edges.
    include_degrees : bool
        If True, also print degree(v1), degree(v2).
    """

    graphs_dir = Path(graphs_dir)

    files = sorted(graphs_dir.glob("graph*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No graph files found")

    if graph_index >= len(files):
        raise RuntimeError(
            f"graph_index={graph_index} is too large. "
            f"Only {len(files)} graph files found."
        )

    f = files[graph_index]

    print("=" * 60)
    print("Reading graph:")
    print(f)
    print("=" * 60)

    d = np.load(f)

    instance_number = int(d["instance_number"])
    N_vertices = int(d["N_vertices_in_LCC"])
    v1 = d["v1_sorted"]
    v2 = d["v2_sorted_by_v1"]

    N_edges = len(v1)

    print(f"instance_number = {instance_number}")
    print(f"N_vertices_in_LCC = {N_vertices}")
    print(f"N_edges = {N_edges}")

    # -------------------------------
    # compute degrees
    # -------------------------------
    deg = np.zeros(N_vertices, dtype=np.int64)

    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    # -------------------------------
    # build edge table
    # -------------------------------
    if include_degrees:
        edges_df = pd.DataFrame({
            "edge_id": np.arange(N_edges),
            "v1": v1,
            "v2": v2,
            "deg_v1": deg[v1],
            "deg_v2": deg[v2],
        })

        edges_df["degree_pair"] = list(zip(edges_df["deg_v1"], edges_df["deg_v2"]))

    else:
        edges_df = pd.DataFrame({
            "edge_id": np.arange(N_edges),
            "v1": v1,
            "v2": v2,
        })

    # -------------------------------
    # print
    # -------------------------------
    print("\nEdges:")

    if max_edges is None:
        print(edges_df.to_string(index=False))
    else:
        print(edges_df.head(max_edges).to_string(index=False))
        print(f"\nPrinted first {min(max_edges, N_edges)} of {N_edges} edges.")

    return {
        "file": f,
        "instance_number": instance_number,
        "N_vertices": N_vertices,
        "N_edges": N_edges,
        "v1": v1,
        "v2": v2,
        "degree": deg,
        "edges_df": edges_df,
    }


###################################


