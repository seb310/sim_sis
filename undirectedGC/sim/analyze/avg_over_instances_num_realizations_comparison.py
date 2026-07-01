import numpy as np
from pathlib import Path


def aggregate_file_group(files_selected, nLCC_selected, tolerance_LCC=None, group_label=""):

    files_selected = list(files_selected)
    nLCC_selected = np.array(nLCC_selected)

    if len(files_selected) == 0:
        raise RuntimeError(f"No files in group {group_label}")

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

        print(f"\n{group_label}")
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
            raise RuntimeError(f"No instances left after LCC filtering for {group_label}")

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

    if len(data_list) > 1:
        V_f_inter = np.var(X_f, axis=0, ddof=1)
    else:
        V_f_inter = np.zeros_like(mean_fractions)

    var_fractions = V_f_intra + V_f_inter

    # =====================================================
    # SKM
    # =====================================================
    mean_skm = np.mean(X_skm, axis=0)

    V_skm_intra = np.mean([d["var_skm"] for d in data_list], axis=0)

    if len(data_list) > 1:
        V_skm_inter = np.var(X_skm, axis=0, ddof=1)
    else:
        V_skm_inter = np.zeros_like(mean_skm)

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


def aggregate_by_Nprocesses(curves_dir, filename_tag="", tolerance_LCC=None):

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
    # group by N_processes
    # -------------------------------
    groups = {}

    for f, inst, nproc, nLCC in meta:
        if nproc not in groups:
            groups[nproc] = []

        groups[nproc].append((f, inst, nLCC))

    print("=" * 60)
    print("Found N_processes values:")
    for nproc in sorted(groups):
        print(f"N_processes = {nproc}: {len(groups[nproc])} files")
    print("=" * 60)

    # -------------------------------
    # aggregate each N_processes group
    # -------------------------------
    results = {}

    for nproc in sorted(groups):

        entries = groups[nproc]

        # Optional safety:
        # if the same instance appears more than once for the same N_processes,
        # keep only one file for that instance.
        one_per_instance = {}

        for f, inst, nLCC in entries:
            if inst not in one_per_instance:
                one_per_instance[inst] = (f, nLCC)

        files_selected = [x[0] for x in one_per_instance.values()]
        nLCC_selected = np.array([x[1] for x in one_per_instance.values()])

        print(f"\nAggregating N_processes = {nproc}")
        print(f"Instances before LCC filtering: {len(files_selected)}")

        res = aggregate_file_group(
            files_selected=files_selected,
            nLCC_selected=nLCC_selected,
            tolerance_LCC=tolerance_LCC,
            group_label=f"N_processes = {nproc}"
        )

        res["N_processes"] = nproc

        results[nproc] = res

        print(f"Final accepted instances: {res['n_instances']}")

    return results



####################### USE THE FUNCTIONS DEFINED ABOVE:

sim_ID_1 = "SIsimUNDIRECTED20260520162403"
sim_ID_2 = "SIsimUNDIRECTED20260522170508"
Nv = "1000"
k = "5"
times_to_plot = [0.0,1.0,2.0]
print(times_to_plot)

curves_dir_1 = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID_1}/N{Nv}_k{k}/Curves"
)

curves_dir_2 = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID_2}/N{Nv}_k{k}/Curves"
)

res_by_nproc = aggregate_by_Nprocesses(
    curves_dir=curves_dir_1,
    filename_tag=sim_ID_1,
    tolerance_LCC=0.03
)

import matplotlib.pyplot as plt

state_to_plot = 0

plt.figure(figsize=(8, 5))

for nproc, res in res_by_nproc.items():

    t = res["time_grid"]

    var_total = res["var_fractions"][:, state_to_plot]

    plt.plot(
        t,
        var_total,
        linewidth=2,
        label=f"N_processes={nproc}, n_instances={res['n_instances']}"
    )

plt.xlabel("Time")
plt.ylabel("Total variance")

plt.title(
    f"Total variance comparison for state {state_to_plot}"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


state_to_plot = 0

plt.figure(figsize=(8, 5))

for nproc, res in res_by_nproc.items():

    t = res["time_grid"]

    plt.plot(
        t,
        res["var_fractions_inter"][:, state_to_plot],
        linewidth=2,
        label=f"Inter, Nproc={nproc}"
    )

plt.xlabel("Time")
plt.ylabel("Inter-instance variance")

plt.title(
    f"Inter-instance variance comparison for state {state_to_plot}"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))

for nproc, res in res_by_nproc.items():

    t = res["time_grid"]

    plt.plot(
        t,
        res["var_fractions_intra"][:, state_to_plot],
        linewidth=2,
        label=f"Intra, Nproc={nproc}"
    )

plt.xlabel("Time")
plt.ylabel("Intra-instance variance")

plt.title(
    f"Intra-instance variance comparison for state {state_to_plot}"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))

for nproc, res in res_by_nproc.items():

    t = res["time_grid"]

    plt.plot(
        t,
        res["var_fractions"][:, state_to_plot],
        linewidth=2,
        label=f"Total, Nproc={nproc}"
    )

plt.xlabel("Time")
plt.ylabel("Total variance")

plt.title(
    f"Total variance comparison for state {state_to_plot}"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()