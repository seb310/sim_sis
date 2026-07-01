import numpy as np
from pathlib import Path


def aggregate_over_instances(curves_dir, filename_tag="", tolerance_LCC=None):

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

        # graph stats
        "mean_LCC": mean_LCC,
        "var_LCC": var_LCC,

        # bookkeeping
        "n_instances": len(data_list),
    }