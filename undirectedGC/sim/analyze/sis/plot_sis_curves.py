#!/usr/bin/env python3
"""
Plot basic SIS simulation outputs.

By default this script finds the most recent SIS run under
simulation_outputs/00_sim_SIS. For beta/gamma sweep runs, set
PARAMETER_SUBDIR explicitly to choose which parameter folder to plot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_ID = None  # e.g. "SISsimUNDIRECTED2026_06_26_155749"
RUN_DIR = None
PARAMETER_SUBDIR = "beta_0p25_gamma_1p0"  # e.g. "beta_0p5_gamma_1p0"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def find_latest_sis_run() -> Path:
    sis_root = repo_root() / "simulation_outputs" / "00_sim_SIS"
    if not sis_root.exists():
        raise FileNotFoundError(f"Missing SIS output directory: {sis_root}")

    run_dirs = [path for path in sis_root.iterdir() if path.is_dir()]
    if not run_dirs:
        raise FileNotFoundError(f"No SIS runs found in {sis_root}")

    return max(run_dirs, key=lambda path: path.stat().st_mtime)


def resolve_parameter_dir(run_dir: Path) -> Path:
    parameter_dirs = sorted(
        path
        for path in run_dir.iterdir()
        if path.is_dir() and path.name.startswith("beta_")
    )
    if PARAMETER_SUBDIR is None:
        if parameter_dirs:
            choices = "\n".join(f"  - {path.name}" for path in parameter_dirs)
            raise ValueError(
                "This SIS run contains beta/gamma parameter subdirectories. "
                "Set PARAMETER_SUBDIR explicitly before plotting.\n"
                f"Available parameter folders:\n{choices}"
            )
        return run_dir

    parameter_dir = run_dir / PARAMETER_SUBDIR
    if not parameter_dir.exists():
        raise FileNotFoundError(
            f"PARAMETER_SUBDIR does not exist under this run: {parameter_dir}"
        )
    return parameter_dir


def find_first_npz(run_dir: Path, subdir: str, prefix: str) -> Path:
    matches = sorted(run_dir.glob(f"**/{subdir}/{prefix}*.npz"))
    if not matches:
        raise FileNotFoundError(
            f"No {prefix}*.npz files found under {run_dir}/**/{subdir}"
        )
    return matches[0]


def build_neighbor_sets(
    n_vertices: int, v1: np.ndarray, v2: np.ndarray
) -> list[set[int]]:
    neigh = [set() for _ in range(n_vertices)]
    for a, b in zip(v1, v2):
        a = int(a)
        b = int(b)
        neigh[a].add(b)
        neigh[b].add(a)
    return neigh


def count_triangles_from_neighbors(neigh: list[set[int]]) -> int:
    triangles = 0
    for u in range(len(neigh)):
        for v in neigh[u]:
            if v <= u:
                continue
            common = neigh[u].intersection(neigh[v])
            triangles += sum(1 for w in common if w > v)

    return triangles


def local_clustering_stats(neigh: list[set[int]]) -> dict[str, float]:
    local_values = []
    local_values_nonzero_degree = []

    for u, neighbors in enumerate(neigh):
        k = len(neighbors)
        if k < 2:
            local_values.append(0.0)
            continue

        links_among_neighbors = 0
        neighbors_list = list(neighbors)
        for i, a in enumerate(neighbors_list):
            for b in neighbors_list[i + 1 :]:
                if b in neigh[a]:
                    links_among_neighbors += 1

        c_u = links_among_neighbors / (k * (k - 1) / 2)
        local_values.append(c_u)
        local_values_nonzero_degree.append(c_u)

    return {
        "avg_local_clustering_all_nodes": float(np.mean(local_values)),
        "avg_local_clustering_degree_ge_2": (
            float(np.mean(local_values_nonzero_degree))
            if local_values_nonzero_degree
            else 0.0
        ),
    }


def edge_multiplicity_stats(
    neigh: list[set[int]], v1: np.ndarray, v2: np.ndarray
) -> dict[str, float]:
    multiplicities = np.array(
        [len(neigh[int(a)].intersection(neigh[int(b)])) for a, b in zip(v1, v2)],
        dtype=np.int64,
    )

    if multiplicities.size == 0:
        return {
            "avg_edge_multiplicity": 0.0,
            "fraction_edges_in_triangles": 0.0,
            "max_edge_multiplicity": 0.0,
        }

    return {
        "avg_edge_multiplicity": float(np.mean(multiplicities)),
        "fraction_edges_in_triangles": float(np.mean(multiplicities > 0)),
        "max_edge_multiplicity": float(np.max(multiplicities)),
    }


def check_required_keys(label: str, data: np.lib.npyio.NpzFile, keys: tuple[str, ...]):
    missing = [key for key in keys if key not in data.files]
    if missing:
        raise KeyError(f"{label} file is missing required keys: {missing}")


def run_graph_checks(graph: np.lib.npyio.NpzFile) -> dict[str, float]:
    check_required_keys(
        "graph",
        graph,
        (
            "N_vertices_full",
            "N_vertices_in_LCC",
            "v1_sorted",
            "v2_sorted_by_v1",
        ),
    )

    n_vertices_full = int(graph["N_vertices_full"])
    n_vertices_lcc = int(graph["N_vertices_in_LCC"])
    v1 = graph["v1_sorted"]
    v2 = graph["v2_sorted_by_v1"]

    deg = np.zeros(n_vertices_lcc, dtype=np.int64)
    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    n_isolated = int(np.count_nonzero(deg == 0))
    total_wedges = int(np.sum(deg * (deg - 1) // 2))
    neigh = build_neighbor_sets(n_vertices_lcc, v1, v2)
    triangles = count_triangles_from_neighbors(neigh)
    local_clustering = local_clustering_stats(neigh)
    edge_multiplicity = edge_multiplicity_stats(neigh, v1, v2)
    mean_degree = float(deg.mean())

    if n_vertices_lcc != n_vertices_full:
        print(
            "[warn] largest connected component does not include all vertices: "
            f"{n_vertices_lcc}/{n_vertices_full}"
        )
    if n_isolated:
        print(f"[warn] graph has {n_isolated} isolated nodes in the saved component")

    print("[graph]")
    print(f"  N full / connected: {n_vertices_full} / {n_vertices_lcc}")
    print(f"  degree min/mean/max: {deg.min()} / {mean_degree:.6g} / {deg.max()}")
    print(f"  total wedges: {total_wedges}")
    print(f"  triangles: {triangles}")
    print(
        f"  avg local clustering (all nodes): {local_clustering['avg_local_clustering_all_nodes']:.6g}"
    )
    print(
        f"  avg local clustering (degree >= 2): {local_clustering['avg_local_clustering_degree_ge_2']:.6g}"
    )
    print(f"  avg edge multiplicity: {edge_multiplicity['avg_edge_multiplicity']:.6g}")
    print(
        f"  fraction edges in triangles: {edge_multiplicity['fraction_edges_in_triangles']:.6g}"
    )
    print(f"  max edge multiplicity: {edge_multiplicity['max_edge_multiplicity']:.6g}")
    print(f"1/(<k> - 1): {1/(mean_degree - 1):.6g}")
    if total_wedges > 0:
        print(f"  triangles / total wedges: {triangles / total_wedges:.6g}")

    return {
        "n_vertices_full": n_vertices_full,
        "n_vertices_lcc": n_vertices_lcc,
        "mean_degree": mean_degree,
        "total_wedges": total_wedges,
        "triangles": triangles,
        **local_clustering,
        **edge_multiplicity,
    }


def run_curve_checks(curves: np.lib.npyio.NpzFile) -> None:
    check_required_keys(
        "curves",
        curves,
        (
            "N_vertices_in_LCC",
            "N_processes",
            "time_grid",
            "mean_fractions",
            "var_fractions",
        ),
    )

    time_grid = curves["time_grid"]
    mean_fractions = curves["mean_fractions"]
    var_fractions = curves["var_fractions"]

    if time_grid.ndim != 1 or np.any(np.diff(time_grid) <= 0):
        raise ValueError("time_grid must be one-dimensional and strictly increasing")
    if mean_fractions.shape[1] != 2:
        raise ValueError(
            f"expected two states, got mean_fractions shape {mean_fractions.shape}"
        )
    if var_fractions.shape != mean_fractions.shape:
        raise ValueError(
            f"var_fractions shape {var_fractions.shape} does not match "
            f"mean_fractions shape {mean_fractions.shape}"
        )
    if not np.all(np.isfinite(mean_fractions)):
        raise ValueError("mean_fractions contains NaN or inf")
    if not np.all(np.isfinite(var_fractions)):
        raise ValueError("var_fractions contains NaN or inf")

    mass_error = float(np.max(np.abs(mean_fractions.sum(axis=1) - 1.0)))
    var_symmetry_error = float(
        np.max(np.abs(var_fractions[:, 0] - var_fractions[:, 1]))
    )
    min_variance = float(np.min(var_fractions))

    print("[curves]")
    print(f"  N connected: {int(curves['N_vertices_in_LCC'])}")
    print(f"  realizations: {int(curves['N_processes'])}")
    print(f"  time range: [{time_grid[0]:.6g}, {time_grid[-1]:.6g}]")
    print(f"  max |s+i-1|: {mass_error:.6e}")
    print(f"  max |Var(s)-Var(i)|: {var_symmetry_error:.6e}")
    print(f"  min variance entry: {min_variance:.6e}")

    if mass_error > 1e-10:
        print("[warn] susceptible and infected fractions do not sum to 1 within 1e-10")
    if var_symmetry_error > 1e-10:
        print("[warn] Var(s) and Var(i) differ by more than 1e-10")
    if min_variance < -1e-12:
        print("[warn] variance has entries below -1e-12")


def plot_curves(curves: np.lib.npyio.NpzFile, graph_stats: dict[str, float]) -> None:
    time_grid = curves["time_grid"]
    mean_fractions = curves["mean_fractions"]
    var_fractions = curves["var_fractions"]

    s_mean = mean_fractions[:, 0]
    i_mean = mean_fractions[:, 1]
    var_s = var_fractions[:, 0]
    dvar_s_dt = np.gradient(var_s, time_grid)

    n_vertices = int(curves["N_vertices_in_LCC"])
    n_processes = int(curves["N_processes"])
    mean_degree = graph_stats["mean_degree"]

    title_suffix = (
        rf"$N={n_vertices}$, $\langle k\rangle={mean_degree:.3g}$, "
        rf"$N_r={n_processes}$"
    )

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, s_mean, linewidth=3, label=r"$s(t)$")
    plt.plot(time_grid, i_mean, linewidth=3, label=r"$i(t)$")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel("fraction", fontsize=18)
    plt.title("SIS simulation mean fractions\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, var_s, linewidth=3, color="tab:blue")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel(r"$\mathrm{Var}(s)$", fontsize=18)
    plt.title("SIS simulation variance\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, dvar_s_dt, linewidth=3, color="tab:blue")
    plt.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
    plt.title(
        "SIS simulation numerical variance derivative\n" + title_suffix, fontsize=18
    )
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()


def main() -> None:
    run_dir = Path(RUN_DIR) if RUN_DIR is not None else find_latest_sis_run()
    search_dir = resolve_parameter_dir(run_dir)
    graph_path = find_first_npz(search_dir, "Graphs", "graph_")
    curves_path = find_first_npz(search_dir, "Curves", "curves_")

    print(f"[info] run: {run_dir}")
    print(f"[info] parameter dir: {search_dir}")
    print(f"[info] graph: {graph_path}")
    print(f"[info] curves: {curves_path}")

    with np.load(graph_path) as graph, np.load(curves_path) as curves:
        graph_stats = run_graph_checks(graph)
        run_curve_checks(curves)
        plot_curves(curves, graph_stats)


if __name__ == "__main__":
    main()
