#!/usr/bin/env python3
"""
Plot basic voter-model simulation outputs.

By default this script finds the most recent voter run under
simulation_outputs/00_sim_voter. For runs with voter-rate parameter folders,
set PARAMETER_SUBDIR explicitly to choose which folder to plot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = None
PARAMETER_SUBDIR = None  # e.g. "voter_rate_1p0"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def find_latest_voter_run() -> Path:
    voter_root = repo_root() / "simulation_outputs" / "00_sim_voter"
    if not voter_root.exists():
        raise FileNotFoundError(f"Missing voter output directory: {voter_root}")

    run_dirs = [path for path in voter_root.iterdir() if path.is_dir()]
    if not run_dirs:
        raise FileNotFoundError(f"No voter runs found in {voter_root}")

    return max(run_dirs, key=lambda path: path.stat().st_mtime)


def resolve_parameter_dir(run_dir: Path) -> Path:
    parameter_dirs = sorted(
        path
        for path in run_dir.iterdir()
        if path.is_dir() and path.name.startswith("voter_rate_")
    )
    if PARAMETER_SUBDIR is None:
        if len(parameter_dirs) == 1:
            return parameter_dirs[0]
        if parameter_dirs:
            choices = "\n".join(f"  - {path.name}" for path in parameter_dirs)
            raise ValueError(
                "This voter run contains voter-rate parameter subdirectories. "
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

    n_edges = int(len(v1))
    n_isolated = int(np.count_nonzero(deg == 0))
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
    print(f"  edges: {n_edges}")
    print(f"  degree min/mean/max: {deg.min()} / {mean_degree:.6g} / {deg.max()}")

    return {
        "n_vertices_full": n_vertices_full,
        "n_vertices_lcc": n_vertices_lcc,
        "n_edges": n_edges,
        "mean_degree": mean_degree,
    }


def run_curve_checks(curves: np.lib.npyio.NpzFile) -> None:
    check_required_keys(
        "curves",
        curves,
        (
            "model_name",
            "edge_rate_rule",
            "contact_rule",
            "voter_rate",
            "N_vertices_in_LCC",
            "N_processes",
            "time_grid",
            "mean_fractions",
            "var_fractions",
            "mean_SI_edges",
        ),
    )

    model_name = str(np.asarray(curves["model_name"]).item())
    edge_rate_rule = str(np.asarray(curves["edge_rate_rule"]).item())
    contact_rule = str(np.asarray(curves["contact_rule"]).item())

    if model_name != "voter":
        raise ValueError(f"expected model_name='voter', got {model_name!r}")
    if edge_rate_rule != "node_voter":
        raise ValueError(f"expected edge_rate_rule='node_voter', got {edge_rate_rule!r}")
    if contact_rule != "node_voter":
        raise ValueError(f"expected contact_rule='node_voter', got {contact_rule!r}")

    time_grid = curves["time_grid"]
    mean_fractions = curves["mean_fractions"]
    var_fractions = curves["var_fractions"]
    mean_discordant_edges = curves["mean_SI_edges"]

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
    if mean_discordant_edges.shape != time_grid.shape:
        raise ValueError(
            f"mean_SI_edges shape {mean_discordant_edges.shape} does not match "
            f"time_grid shape {time_grid.shape}"
        )
    if not np.all(np.isfinite(mean_fractions)):
        raise ValueError("mean_fractions contains NaN or inf")
    if not np.all(np.isfinite(var_fractions)):
        raise ValueError("var_fractions contains NaN or inf")
    if not np.all(np.isfinite(mean_discordant_edges)):
        raise ValueError("mean_SI_edges contains NaN or inf")

    mass_error = float(np.max(np.abs(mean_fractions.sum(axis=1) - 1.0)))
    var_symmetry_error = float(
        np.max(np.abs(var_fractions[:, 0] - var_fractions[:, 1]))
    )
    min_variance = float(np.min(var_fractions))
    min_discordant_edges = float(np.min(mean_discordant_edges))

    print("[curves]")
    print(f"  N connected: {int(curves['N_vertices_in_LCC'])}")
    print(f"  realizations: {int(curves['N_processes'])}")
    print(f"  voter_rate: {float(np.asarray(curves['voter_rate']).item()):.6g}")
    print(f"  time range: [{time_grid[0]:.6g}, {time_grid[-1]:.6g}]")
    print(f"  max |x0+x1-1|: {mass_error:.6e}")
    print(f"  max |Var(x0)-Var(x1)|: {var_symmetry_error:.6e}")
    print(f"  min variance entry: {min_variance:.6e}")
    print(f"  min mean discordant edges: {min_discordant_edges:.6e}")

    if mass_error > 1e-10:
        print("[warn] state fractions do not sum to 1 within 1e-10")
    if var_symmetry_error > 1e-10:
        print("[warn] Var(x0) and Var(x1) differ by more than 1e-10")
    if min_variance < -1e-12:
        print("[warn] variance has entries below -1e-12")
    if min_discordant_edges < -1e-12:
        print("[warn] mean discordant-edge count has entries below -1e-12")


def plot_voter_curves(
    curves: np.lib.npyio.NpzFile, graph_stats: dict[str, float]
) -> None:
    time_grid = curves["time_grid"]
    mean_state_fractions = curves["mean_fractions"]
    var_state_fractions = curves["var_fractions"]
    mean_discordant_edges = curves["mean_SI_edges"]

    state_0_mean = mean_state_fractions[:, 0]
    state_1_mean = mean_state_fractions[:, 1]
    var_state_1 = var_state_fractions[:, 1]

    n_vertices = int(curves["N_vertices_in_LCC"])
    n_processes = int(curves["N_processes"])
    mean_degree = graph_stats["mean_degree"]
    voter_rate = float(np.asarray(curves["voter_rate"]).item())

    title_suffix = (
        rf"$N={n_vertices}$, $\langle k\rangle={mean_degree:.3g}$, "
        rf"$N_r={n_processes}$, $q={voter_rate:.3g}$"
    )

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, state_0_mean, linewidth=3, label="state 0")
    plt.plot(time_grid, state_1_mean, linewidth=3, label="state 1")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel("fraction", fontsize=18)
    plt.title("Voter simulation mean state fractions\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, var_state_1, linewidth=3, color="tab:blue")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel("variance", fontsize=18)
    plt.title("Voter simulation state-1 fraction variance\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(time_grid, mean_discordant_edges, linewidth=3, color="tab:green")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel("mean discordant edges", fontsize=18)
    plt.title("Voter simulation discordant edges\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()


def main() -> None:
    run_dir = Path(RUN_DIR) if RUN_DIR is not None else find_latest_voter_run()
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
        plot_voter_curves(curves, graph_stats)


if __name__ == "__main__":
    main()
