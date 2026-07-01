import numpy as np
from pathlib import Path


def aggregate_over_instances_avec_ikm(curves_dir, filename_tag="", tolerance_LCC=None):

    curves_dir = Path(curves_dir)
    files = list(curves_dir.glob("curves_instanceNo*.npz"))

    if not files:
        raise RuntimeError("No curve files found")

    # -------------------------------
    # load metadata first
    # -------------------------------
    meta = []
    for f in files:
        d = np.load(f)
        meta.append((
            f,
            int(d["instance_number"]),
            int(d["N_processes"]),
            int(d["N_vertices_in_LCC"])
        ))

    # -------------------------------
    # group by instance (keep max N_processes)
    # -------------------------------
    best_per_instance = {}

    for f, inst, nproc, nLCC in meta:
        if inst not in best_per_instance or nproc > best_per_instance[inst][0]:
            best_per_instance[inst] = (nproc, f, nLCC)

    # extract selected files + LCC values
    selected = list(best_per_instance.values())

    files_selected = [x[1] for x in selected]
    nLCC_selected = np.array([x[2] for x in selected])

    if len(files_selected) == 0:
        raise RuntimeError("No valid instances after grouping")

    print(f"Instances after max-Nprocess selection: {len(files_selected)}")

    # -------------------------------
    # tolerance filtering on LCC
    # -------------------------------
    if tolerance_LCC is not None:

        median_LCC = np.median(nLCC_selected)

        mask = (
            np.abs(nLCC_selected - median_LCC)
            <= tolerance_LCC * median_LCC
        )

        rejected = np.sum(~mask)

        print(f"Median LCC before filtering: {median_LCC:.3f}")
        print(f"LCC tolerance: ±{100*tolerance_LCC:.2f}%")
        print(
            f"LCC accepted range: "
            f"[{(1-tolerance_LCC)*median_LCC:.3f}, "
            f"{(1+tolerance_LCC)*median_LCC:.3f}]"
        )

        print(f"Rejected instances: {rejected}")
        print(f"Accepted instances: {np.sum(mask)}")

        files_selected = [f for f, m in zip(files_selected, mask) if m]
        nLCC_selected = nLCC_selected[mask]

        if len(files_selected) == 0:
            raise RuntimeError("No instances left after LCC tolerance filtering")

    # -------------------------------
    # load filtered data
    # -------------------------------
    data_list = [np.load(f) for f in files_selected]

    # -------------------------------
    # stack helper
    # -------------------------------
    def stack(key):
        return np.stack([d[key] for d in data_list], axis=0)

    X_f = stack("mean_fractions")
    X_skm = stack("mean_skm")
    X_ikm = stack("mean_ikm")

    # =====================================================
    # FRACTIONS
    # =====================================================
    mean_fractions = np.mean(X_f, axis=0)

    V_f_intra = np.mean([d["var_fractions"] for d in data_list], axis=0)
    V_f_inter = np.var(X_f, axis=0, ddof=1)

    var_fractions = V_f_intra + V_f_inter

    # =====================================================
    # SKM
    # =====================================================
    mean_skm = np.mean(X_skm, axis=0)

    V_skm_intra = np.mean([d["var_skm"] for d in data_list], axis=0)
    V_skm_inter = np.var(X_skm, axis=0, ddof=1)

    var_skm = V_skm_intra + V_skm_inter

    # =====================================================
    # IKM
    # =====================================================
    mean_ikm = np.mean(X_ikm, axis=0)

    V_ikm_intra = np.mean([d["var_ikm"] for d in data_list], axis=0)
    V_ikm_inter = np.var(X_ikm, axis=0, ddof=1)

    var_ikm = V_ikm_intra + V_ikm_inter

    # =====================================================
    # LCC stats
    # =====================================================
    mean_LCC = np.mean(nLCC_selected)

    if len(nLCC_selected) > 1:
        var_LCC = np.var(nLCC_selected, ddof=1)
    else:
        var_LCC = 0.0

    time_grid = data_list[0]["time_grid"]

    return {

        "time_grid": time_grid,

        # fractions
        "mean_fractions": mean_fractions,
        "var_fractions": var_fractions,
        "var_fractions_intra": V_f_intra,
        "var_fractions_inter": V_f_inter,

        # skm
        "mean_skm": mean_skm,
        "var_skm": var_skm,
        "var_skm_intra": V_skm_intra,
        "var_skm_inter": V_skm_inter,

        # ikm
        "mean_ikm": mean_ikm,
        "var_ikm": var_ikm,
        "var_ikm_intra": V_ikm_intra,
        "var_ikm_inter": V_ikm_inter,

        # graph stats
        "mean_LCC": mean_LCC,
        "var_LCC": var_LCC,

        # bookkeeping
        "n_instances": len(data_list),
    }

###############################################################
###############################################################
###############################################################

import numpy as np
from pathlib import Path


def read_one_instance_avec_ikm(
    curves_dir,
    instance_number,
    N_processes,
    filename_tag="",
):
    """
    Read one saved curve file for one graph instance and one N_processes value.

    Returns
    -------
    result : dict
        Contains:
            time_grid
            s(t), i(t)
            var_s(t), var_i(t)
            skm(t), ikm(t)
            var_skm(t), var_ikm(t)
            metadata
    """

    curves_dir = Path(curves_dir)

    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No curve files found")

    matches = []

    for f in files:
        d = np.load(f)

        inst = int(d["instance_number"])
        nproc = int(d["N_processes"])

        if inst == instance_number and nproc == N_processes:
            matches.append(f)

    if len(matches) == 0:
        raise RuntimeError(
            f"No file found for instance_number={instance_number}, "
            f"N_processes={N_processes}, filename_tag='{filename_tag}'"
        )

    if len(matches) > 1:
        print("Warning: multiple matching files found. Using the first one:")
        for f in matches:
            print("   ", f)

    f = matches[0]
    d = np.load(f)

    # -------------------------------
    # robust key reader
    # handles both var_skm and var_Skm style names
    # -------------------------------
    def get_key(*possible_keys):
        for key in possible_keys:
            if key in d.files:
                return d[key]
        raise KeyError(f"None of these keys found: {possible_keys}")

    time_grid = d["time_grid"]

    mean_fractions = d["mean_fractions"]
    var_fractions = d["var_fractions"]

    mean_skm = d["mean_skm"]
    mean_ikm = d["mean_ikm"]

    var_skm = get_key("var_skm", "var_Skm")
    var_ikm = get_key("var_ikm", "var_Ikm")

    # -------------------------------
    # extract s(t), i(t)
    # assumes SI model:
    # state 0 = S
    # state 1 = I
    # -------------------------------
    s = mean_fractions[:, 0]
    i = mean_fractions[:, 1]

    var_s = var_fractions[:, 0]
    var_i = var_fractions[:, 1]

    print("=" * 60)
    print("Read one instance curve file:")
    print(f)
    print("=" * 60)
    print(f"instance_number = {int(d['instance_number'])}")
    print(f"N_processes     = {int(d['N_processes'])}")
    print(f"N_vertices_full = {int(d['N_vertices_full'])}")
    print(f"N_vertices_LCC  = {int(d['N_vertices_in_LCC'])}")
    print(f"time_grid shape = {time_grid.shape}")
    print(f"s shape         = {s.shape}")
    print(f"i shape         = {i.shape}")
    print(f"skm shape       = {mean_skm.shape}")
    print(f"ikm shape       = {mean_ikm.shape}")
    print("=" * 60)

    return {
        "file": f,

        "time_grid": time_grid,

        # fractions
        "s": s,
        "i": i,
        "var_s": var_s,
        "var_i": var_i,

        "mean_fractions": mean_fractions,
        "var_fractions": var_fractions,

        # skm / ikm
        "skm": mean_skm,
        "ikm": mean_ikm,
        "var_skm": var_skm,
        "var_ikm": var_ikm,

        # metadata
        "instance_number": int(d["instance_number"]),
        "N_processes": int(d["N_processes"]),
        "N_vertices_full": int(d["N_vertices_full"]),
        "N_vertices_in_LCC": int(d["N_vertices_in_LCC"]),
        "p_edges": float(d["p_edges"]),
    }

import numpy as np


def find_k_range_from_km_time_array(X, atol=0.0):
    """
    Find active k range in an array shaped either:

        X[t, k, m]   # time-dependent skm/ikm
        X[k, m]      # one time slice

    Returns
    -------
    kmin, kmax, k_values
    """

    X = np.asarray(X)

    if X.ndim == 3:
        # active over time and m
        active_k = np.any(np.abs(X) > atol, axis=(0, 2))

    elif X.ndim == 2:
        # active over m
        active_k = np.any(np.abs(X) > atol, axis=1)

    else:
        raise ValueError(
            f"Expected X with shape (time, k, m) or (k, m), got {X.shape}"
        )

    active_indices = np.flatnonzero(active_k)

    if len(active_indices) == 0:
        raise RuntimeError("No active k values found in array")

    kmin = int(active_indices[0])
    kmax = int(active_indices[-1])

    k_values = np.arange(kmin, kmax + 1, dtype=np.int64)

    return kmin, kmax, k_values