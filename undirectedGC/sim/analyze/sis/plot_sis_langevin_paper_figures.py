#!/usr/bin/env python3
"""
SIS Langevin/AME plots for paper.

Figure 1 compares Gillespie variances with the AME-driven Langevin variance
for one Poisson graph family across several infection rates.

Figure 2 compares the same variance approximation across increasing Poisson
graph densities for two epidemic regimes.

Figure 3 compares the same variance approximation across k-regular random
graphs with different regular degrees.

Figure 4 compares the same variance approximation on a truncated power-law
graph family.

Figure 5 compares the same variance approximation across increasing network
sizes for one truncated Poisson graph family.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# LaTeX preamble
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath, amssymb, bm}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
    }
)

# ============================================================
# Figure 1 configuration
# ============================================================

RUN_ID = "SISsimUNDIRECTED2026_06_26_125735"
GRAPH_OUTPUT_SUBDIR = "poisson_N1000_k5p0"
BETAS = (0.25, 0.33, 0.5, 1.0)
GAMMA = 1.0
INSTANCE_TAG = "instanceNo0000"
N_TIME_POINTS = 300
T_MAX_PLOT = 20

# "fraction" plots Var(s), where s = S/N.
# "count" plots Var(S), where S is the susceptible count.
VARIANCE_SCALE = "fraction"

SHOW_SIM_DRIVEN_LANGEVIN = False
SIM_MARK_EVERY = 2

SAVE_FIGURES = False
SHOW_FIGURES = True
FIGURE_OUTPUT_DIR = None


# ============================================================
# Figure 2 configuration
# ============================================================

FIGURE2_N_TIME_POINTS = 650
FIGURE2_T_MAX_PLOT = 20
FIGURE2_SIM_MARK_EVERY = 3

FIGURE2_INPUTS = (
    {
        "row": 0,
        "col": 0,
        "beta": 0.25,
        "lmbd": 3,
        "run_id": "SISsimUNDIRECTED2026_06_26_152950",
        "graph_output_subdir": "poisson_N100_k3p0",
    },
    {
        "row": 0,
        "col": 1,
        "beta": 0.25,
        "lmbd": 5,
        "run_id": "SISsimUNDIRECTED2026_06_26_155159",
        "graph_output_subdir": "poisson_N100_k5p0",
    },
    {
        "row": 0,
        "col": 2,
        "beta": 0.25,
        "lmbd": 10,
        "run_id": "SISsimUNDIRECTED2026_06_26_155749",
        "graph_output_subdir": "poisson_N100_k10p0",
    },
    {
        "row": 1,
        "col": 0,
        "beta": 1.0,
        "lmbd": 3,
        "run_id": "SISsimUNDIRECTED2026_06_26_152950",
        "graph_output_subdir": "poisson_N100_k3p0",
    },
    {
        "row": 1,
        "col": 1,
        "beta": 1.0,
        "lmbd": 5,
        "run_id": "SISsimUNDIRECTED2026_06_26_155159",
        "graph_output_subdir": "poisson_N100_k5p0",
    },
    {
        "row": 1,
        "col": 2,
        "beta": 1.0,
        "lmbd": 10,
        "run_id": "SISsimUNDIRECTED2026_06_26_155749",
        "graph_output_subdir": "poisson_N100_k10p0",
    },
)


# ============================================================
# Figure 3 configuration
# ============================================================

PLOT_FIGURE3 = True
FIGURE3_N_TIME_POINTS = 650
FIGURE3_T_MAX_PLOT = 20
FIGURE3_SIM_MARK_EVERY = 10

# The default beta choices keep beta * k / gamma = 2 across panels.
FIGURE3_INPUTS = (
    {
        "col": 0,
        "k_regular": 4,
        "beta": 0.5,
        "run_id": "SISsimUNDIRECTED2026_06_27_153258",
        "graph_output_subdir": "k_regular_N1000_k4p0",
    },
    {
        "col": 1,
        "k_regular": 8,
        "beta": 0.25,
        "run_id": "SISsimUNDIRECTED2026_06_27_155658",
        "graph_output_subdir": "k_regular_N1000_k8p0",
    },
    {
        "col": 2,
        "k_regular": 16,
        "beta": 0.125,
        "run_id": "SISsimUNDIRECTED2026_06_27_161456",
        "graph_output_subdir": "k_regular_N1000_k16p0",
    },
)


# ============================================================
# Figure 4 configuration
# ============================================================

PLOT_FIGURE4 = True
FIGURE4_N_TIME_POINTS = 650
FIGURE4_T_MAX_PLOT = 20
FIGURE4_SIM_MARK_EVERY = 6

FIGURE4_INPUT = {
    "beta": 0.25,
    "power_law_exponent": 1.0,
    "power_law_kmin": 3,
    "power_law_kmax": 20,
    "run_id": "SISsimUNDIRECTED2026_06_27_182033",
    "graph_output_subdir": "power_law_N1000_exp1p0_kmin3_kmax20_kmean8p58066",
}


# ============================================================
# Figure 5 configuration
# ============================================================

PLOT_FIGURE5 = True
FIGURE5_N_TIME_POINTS = 650
FIGURE5_T_MAX_PLOT = 15
FIGURE5_SIM_MARK_EVERY = 3

# Placeholder scaffold: all panels currently use the completed N=2000 run.
# Replace the run_id and graph_output_subdir for N=500 and N=4000 once those
# simulations and Langevin analyses are available.
FIGURE5_INPUTS = (
    {
        "col": 0,
        "display_N": 500,
        "beta": 0.5,
        "run_id": "SISsimUNDIRECTED2026_07_01_114818",
        "graph_output_subdir": "poisson_N2000_k5p0",
    },
    {
        "col": 1,
        "display_N": 2000,
        "beta": 0.5,
        "run_id": "SISsimUNDIRECTED2026_07_01_114818",
        "graph_output_subdir": "poisson_N2000_k5p0",
    },
    {
        "col": 2,
        "display_N": 4000,
        "beta": 0.5,
        "run_id": "SISsimUNDIRECTED2026_07_01_114818",
        "graph_output_subdir": "poisson_N2000_k5p0",
    },
)


@dataclass(frozen=True)
class FigureInput:
    beta: float
    parameter_subdir: str
    analysis_path: Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def value_output_label(value: float) -> str:
    text = f"{value:g}"
    if "." not in text:
        text = f"{value:.1f}"
    return text.replace(".", "p")


def sis_parameter_output_label(beta: float, gamma: float) -> str:
    return f"beta_{value_output_label(beta)}_gamma_{value_output_label(gamma)}"


def figure1_input_for_beta(beta: float) -> FigureInput:
    parameter_subdir = sis_parameter_output_label(beta, GAMMA)
    analysis_path = (
        repo_root()
        / "simulation_outputs"
        / "00_sim_SIS"
        / RUN_ID
        / parameter_subdir
        / "Langevin"
        / GRAPH_OUTPUT_SUBDIR
        / f"langevin_3D_SIS_VarXS_{INSTANCE_TAG}_Ntime{N_TIME_POINTS}.npz"
    )

    return FigureInput(
        beta=beta,
        parameter_subdir=parameter_subdir,
        analysis_path=analysis_path,
    )


def collect_figure1_inputs() -> tuple[list[FigureInput], list[FigureInput]]:
    inputs = [figure1_input_for_beta(beta) for beta in BETAS]
    available = [item for item in inputs if item.analysis_path.exists()]
    missing = [item for item in inputs if not item.analysis_path.exists()]
    return available, missing


def analysis_path_for_input(
    *,
    run_id: str,
    beta: float,
    graph_output_subdir: str,
    n_time_points: int,
) -> tuple[str, Path]:
    parameter_subdir = sis_parameter_output_label(beta, GAMMA)
    analysis_path = (
        repo_root()
        / "simulation_outputs"
        / "00_sim_SIS"
        / run_id
        / parameter_subdir
        / "Langevin"
        / graph_output_subdir
        / f"langevin_3D_SIS_VarXS_{INSTANCE_TAG}_Ntime{n_time_points}.npz"
    )
    return parameter_subdir, analysis_path


def collect_figure2_inputs() -> tuple[list[dict], list[dict]]:
    inputs = []

    for spec in FIGURE2_INPUTS:
        parameter_subdir, analysis_path = analysis_path_for_input(
            run_id=spec["run_id"],
            beta=spec["beta"],
            graph_output_subdir=spec["graph_output_subdir"],
            n_time_points=FIGURE2_N_TIME_POINTS,
        )
        item = dict(spec)
        item["parameter_subdir"] = parameter_subdir
        item["analysis_path"] = analysis_path
        inputs.append(item)

    available = [item for item in inputs if item["analysis_path"].exists()]
    missing = [item for item in inputs if not item["analysis_path"].exists()]
    return available, missing


def collect_figure3_inputs() -> tuple[list[dict], list[dict]]:
    inputs = []

    for spec in FIGURE3_INPUTS:
        parameter_subdir, analysis_path = analysis_path_for_input(
            run_id=spec["run_id"],
            beta=spec["beta"],
            graph_output_subdir=spec["graph_output_subdir"],
            n_time_points=FIGURE3_N_TIME_POINTS,
        )
        item = dict(spec)
        item["parameter_subdir"] = parameter_subdir
        item["analysis_path"] = analysis_path
        inputs.append(item)

    available = [item for item in inputs if item["analysis_path"].exists()]
    missing = [item for item in inputs if not item["analysis_path"].exists()]
    return available, missing


def figure4_input() -> dict:
    parameter_subdir, analysis_path = analysis_path_for_input(
        run_id=FIGURE4_INPUT["run_id"],
        beta=FIGURE4_INPUT["beta"],
        graph_output_subdir=FIGURE4_INPUT["graph_output_subdir"],
        n_time_points=FIGURE4_N_TIME_POINTS,
    )
    item = dict(FIGURE4_INPUT)
    item["parameter_subdir"] = parameter_subdir
    item["analysis_path"] = analysis_path
    return item


def collect_figure5_inputs() -> tuple[list[dict], list[dict]]:
    inputs = []

    for spec in FIGURE5_INPUTS:
        parameter_subdir, analysis_path = analysis_path_for_input(
            run_id=spec["run_id"],
            beta=spec["beta"],
            graph_output_subdir=spec["graph_output_subdir"],
            n_time_points=FIGURE5_N_TIME_POINTS,
        )
        item = dict(spec)
        item["parameter_subdir"] = parameter_subdir
        item["analysis_path"] = analysis_path
        inputs.append(item)

    available = [item for item in inputs if item["analysis_path"].exists()]
    missing = [item for item in inputs if not item["analysis_path"].exists()]
    return available, missing


def require_keys(data: np.lib.npyio.NpzFile, path: Path, keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in data.files]
    if missing:
        raise KeyError(f"{path} is missing required arrays: {missing}")


def load_variance_series(
    path: Path, variance_scale: str
) -> dict[str, np.ndarray | float]:
    with np.load(path, allow_pickle=False) as data:
        require_keys(
            data,
            path,
            (
                "time_grid",
                "snapshot_var_XS_fraction",
                "snapshot_var_XS_count",
                "var_XS_fraction_langevin_AMEdriven",
                "var_XS_count_langevin_AMEdriven",
                "var_XS_fraction_langevin",
                "var_XS_count_langevin",
                "beta",
                "gamma",
                "N",
                "mean_degree",
            ),
        )

        if variance_scale == "fraction":
            sim_var = data["snapshot_var_XS_fraction"].copy()
            ame_langevin_var = data["var_XS_fraction_langevin_AMEdriven"].copy()
            sim_driven_var = data["var_XS_fraction_langevin"].copy()
        elif variance_scale == "count":
            sim_var = data["snapshot_var_XS_count"].copy()
            ame_langevin_var = data["var_XS_count_langevin_AMEdriven"].copy()
            sim_driven_var = data["var_XS_count_langevin"].copy()
        else:
            raise ValueError("VARIANCE_SCALE must be either 'fraction' or 'count'")

        return {
            "time_grid": data["time_grid"].copy(),
            "sim_var": sim_var,
            "ame_langevin_var": ame_langevin_var,
            "sim_driven_var": sim_driven_var,
            "beta": float(data["beta"]),
            "gamma": float(data["gamma"]),
            "N": int(data["N"]),
            "mean_degree": float(data["mean_degree"]),
        }


def plot_figure1() -> None:
    available, missing = collect_figure1_inputs()

    print("Figure 1 input check")
    print("--------------------")
    for item in available:
        print(f"[ok]      beta={item.beta:g}: {item.analysis_path}")
    for item in missing:
        print(f"[missing] beta={item.beta:g}: {item.analysis_path}")

    if missing:
        missing_betas = ", ".join(f"{item.beta:g}" for item in missing)
        raise FileNotFoundError(
            "Cannot plot Figure 1 until all Langevin analysis outputs exist. "
            f"Missing beta values: {missing_betas}"
        )

    n_panels = len(available)
    n_cols = 2
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(10.5, 7.0),
        sharex=True,
        sharey=True,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    subplot_labels = ("a", "b", "c", "d", "e", "f")

    for panel_idx, (ax, item) in enumerate(zip(axes_flat, available)):
        series = load_variance_series(item.analysis_path, VARIANCE_SCALE)
        time_grid = series["time_grid"]

        if T_MAX_PLOT is None:
            plot_mask = np.ones_like(time_grid, dtype=bool)
        else:
            plot_mask = time_grid <= T_MAX_PLOT

        marker_mask = np.zeros_like(plot_mask, dtype=bool)
        marker_indices = np.flatnonzero(plot_mask)[::SIM_MARK_EVERY]
        marker_mask[marker_indices] = True

        ax.plot(
            time_grid[marker_mask],
            series["sim_var"][marker_mask],
            linestyle="none",
            marker="x",
            markersize=5,
            markeredgewidth=1.2,
            color="gray",
            label="Gillespie",
        )
        ax.plot(
            time_grid[plot_mask],
            series["ame_langevin_var"][plot_mask],
            linewidth=1.0,
            color="k",
            # label="AME-driven Langevin",
            label="Langevin",
        )

        if SHOW_SIM_DRIVEN_LANGEVIN:
            ax.plot(
                time_grid[plot_mask],
                series["sim_driven_var"][plot_mask],
                linewidth=1.6,
                linestyle="--",
                color="r",
                label="simulation-driven Langevin",
            )

        ax.set_title(rf"$\beta={series['beta']:.2g}$")
        ax.text(
            -0.08,
            1.11,
            f"({subplot_labels[panel_idx]})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=14,
        )
        ax.grid(False)

    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    ylabel = (
        r"$\mathrm{Var}(s)$" if VARIANCE_SCALE == "fraction" else r"$\mathrm{Var}(S)$"
    )
    for ax in axes_flat[-n_cols:]:
        ax.set_xlabel(r"$t$")
    for ax in axes_flat[::n_cols]:
        ax.set_ylabel(ylabel)

    first_series = load_variance_series(available[0].analysis_path, VARIANCE_SCALE)
    # fig.suptitle(
    #     rf"SIS variance on Poisson graphs, "
    #     rf"$N={first_series['N']}$, "
    #     rf"$\langle k\rangle\approx {first_series['mean_degree']:.3g}$, "
    #     rf"$\gamma={GAMMA:g}$",
    #     y=0.995,
    # )

    axes_flat[0].legend(frameon=False)
    fig.tight_layout()

    if SAVE_FIGURES:
        output_dir = (
            Path(FIGURE_OUTPUT_DIR)
            if FIGURE_OUTPUT_DIR is not None
            else repo_root() / "figures" / "sis_langevin"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"figure1_sis_variance_{GRAPH_OUTPUT_SUBDIR}.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def plot_figure2() -> None:
    available, missing = collect_figure2_inputs()

    print()
    print("Figure 2 input check")
    print("--------------------")
    for item in available:
        print(
            f"[ok]      row={item['row']} col={item['col']} "
            f"beta={item['beta']:g} lambda={item['lmbd']:g}: {item['analysis_path']}"
        )
    for item in missing:
        print(
            f"[missing] row={item['row']} col={item['col']} "
            f"beta={item['beta']:g} lambda={item['lmbd']:g}: {item['analysis_path']}"
        )

    if missing:
        raise FileNotFoundError(
            "Cannot plot Figure 2 until all Langevin analysis outputs exist."
        )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.0, 6.8),
        sharex=True,
        sharey=True,
    )

    column_titles = {}

    for item in available:
        ax = axes[item["row"], item["col"]]
        series = load_variance_series(item["analysis_path"], VARIANCE_SCALE)
        time_grid = series["time_grid"]

        if FIGURE2_T_MAX_PLOT is None:
            plot_mask = np.ones_like(time_grid, dtype=bool)
        else:
            plot_mask = time_grid <= FIGURE2_T_MAX_PLOT

        marker_mask = np.zeros_like(plot_mask, dtype=bool)
        marker_indices = np.flatnonzero(plot_mask)[::FIGURE2_SIM_MARK_EVERY]
        marker_mask[marker_indices] = True

        ax.plot(
            time_grid[marker_mask],
            series["sim_var"][marker_mask],
            linestyle="none",
            marker="x",
            markersize=5,
            markeredgewidth=1.2,
            color="gray",
            label="Gillespie",
        )
        ax.plot(
            time_grid[plot_mask],
            series["ame_langevin_var"][plot_mask],
            linewidth=1.0,
            color="k",
            label="Langevin",
        )

        if SHOW_SIM_DRIVEN_LANGEVIN:
            ax.plot(
                time_grid[plot_mask],
                series["sim_driven_var"][plot_mask],
                linewidth=1.6,
                linestyle="--",
                color="r",
                label="simulation-driven Langevin",
            )

        if item["col"] not in column_titles:
            column_titles[item["col"]] = (
                rf"$\lambda={item['lmbd']:g}$, "
                rf"$\langle k\rangle={series['mean_degree']:.2f}$"
            )

        if item["col"] == 0:
            ax.set_ylabel(
                rf"$\beta={series['beta']:.2g}$"
                + "\n"
                + (
                    r"$\mathrm{Var}(s)$"
                    if VARIANCE_SCALE == "fraction"
                    else r"$\mathrm{Var}(S)$"
                )
            )

        if item["row"] == 1:
            ax.set_xlabel(r"$t$")

        ax.grid(False)

    for col, title in column_titles.items():
        axes[0, col].set_title(title)

    axes[0, 0].legend(frameon=False)
    fig.tight_layout()

    if SAVE_FIGURES:
        output_dir = (
            Path(FIGURE_OUTPUT_DIR)
            if FIGURE_OUTPUT_DIR is not None
            else repo_root() / "figures" / "sis_langevin"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "figure2_sis_variance_density_sweep.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def plot_figure3() -> None:
    available, missing = collect_figure3_inputs()

    print()
    print("Figure 3 input check")
    print("--------------------")
    for item in available:
        print(
            f"[ok]      col={item['col']} k={item['k_regular']:g} "
            f"beta={item['beta']:g}: {item['analysis_path']}"
        )
    for item in missing:
        print(
            f"[missing] col={item['col']} k={item['k_regular']:g} "
            f"beta={item['beta']:g}: {item['analysis_path']}"
        )

    if missing:
        raise FileNotFoundError(
            "Cannot plot Figure 3 until all Langevin analysis outputs exist."
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 3.6),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    subplot_labels = ("a", "b", "c")

    for item in available:
        ax = axes[item["col"]]
        series = load_variance_series(item["analysis_path"], VARIANCE_SCALE)
        time_grid = series["time_grid"]

        if FIGURE3_T_MAX_PLOT is None:
            plot_mask = np.ones_like(time_grid, dtype=bool)
        else:
            plot_mask = time_grid <= FIGURE3_T_MAX_PLOT

        marker_mask = np.zeros_like(plot_mask, dtype=bool)
        marker_indices = np.flatnonzero(plot_mask)[::FIGURE3_SIM_MARK_EVERY]
        marker_mask[marker_indices] = True

        ax.plot(
            time_grid[marker_mask],
            series["sim_var"][marker_mask],
            linestyle="none",
            marker="x",
            markersize=5,
            markeredgewidth=1.2,
            color="gray",
            label="Gillespie",
        )
        ax.plot(
            time_grid[plot_mask],
            series["ame_langevin_var"][plot_mask],
            linewidth=1.0,
            color="k",
            label="Langevin",
        )

        if SHOW_SIM_DRIVEN_LANGEVIN:
            ax.plot(
                time_grid[plot_mask],
                series["sim_driven_var"][plot_mask],
                linewidth=1.6,
                linestyle="--",
                color="r",
                label="simulation-driven Langevin",
            )

        ax.set_title(
            rf"$k={item['k_regular']:g}$, "
            rf"$\beta={series['beta']:.3g}$ "
            # rf"$\langle k\rangle={series['mean_degree']:.2f}$"
        )
        ax.set_xlabel(rf"$t$" + "\n" + rf"({subplot_labels[item['col']]})")
        ax.grid(False)

    ylabel = (
        r"$\mathrm{Var}(s)$" if VARIANCE_SCALE == "fraction" else r"$\mathrm{Var}(S)$"
    )
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.tight_layout()

    if SAVE_FIGURES:
        output_dir = (
            Path(FIGURE_OUTPUT_DIR)
            if FIGURE_OUTPUT_DIR is not None
            else repo_root() / "figures" / "sis_langevin"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "figure3_sis_variance_k_regular_sweep.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def plot_figure4() -> None:
    item = figure4_input()

    print()
    print("Figure 4 input check")
    print("--------------------")
    if item["analysis_path"].exists():
        print(
            f"[ok]      beta={item['beta']:g} "
            f"alpha=-{item['power_law_exponent']:g}: {item['analysis_path']}"
        )
    else:
        print(
            f"[missing] beta={item['beta']:g} "
            f"alpha=-{item['power_law_exponent']:g}: {item['analysis_path']}"
        )
        raise FileNotFoundError(
            "Cannot plot Figure 4 until the Langevin analysis output exists."
        )

    series = load_variance_series(item["analysis_path"], VARIANCE_SCALE)
    time_grid = series["time_grid"]

    if FIGURE4_T_MAX_PLOT is None:
        plot_mask = np.ones_like(time_grid, dtype=bool)
    else:
        plot_mask = time_grid <= FIGURE4_T_MAX_PLOT

    marker_mask = np.zeros_like(plot_mask, dtype=bool)
    marker_indices = np.flatnonzero(plot_mask)[::FIGURE4_SIM_MARK_EVERY]
    marker_mask[marker_indices] = True

    fig, ax = plt.subplots(figsize=(4.6, 3.6))

    ax.plot(
        time_grid[marker_mask],
        series["sim_var"][marker_mask],
        linestyle="none",
        marker="x",
        markersize=5,
        markeredgewidth=1.2,
        color="gray",
        label="Gillespie",
    )
    ax.plot(
        time_grid[plot_mask],
        series["ame_langevin_var"][plot_mask],
        linewidth=1.0,
        color="k",
        label="Langevin",
    )

    if SHOW_SIM_DRIVEN_LANGEVIN:
        ax.plot(
            time_grid[plot_mask],
            series["sim_driven_var"][plot_mask],
            linewidth=1.6,
            linestyle="--",
            color="r",
            label="simulation-driven Langevin",
        )

    ax.set_title(
        rf"$\alpha={item['power_law_exponent']:g}$ "
        # rf"$k\in[{item['power_law_kmin']}, {item['power_law_kmax']}]$, "
        # rf"$\langle k\rangle={series['mean_degree']:.2f}$"
    )
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(
        r"$\mathrm{Var}(s)$" if VARIANCE_SCALE == "fraction" else r"$\mathrm{Var}(S)$"
    )
    ax.legend(frameon=False)
    ax.grid(False)
    fig.tight_layout()

    if SAVE_FIGURES:
        output_dir = (
            Path(FIGURE_OUTPUT_DIR)
            if FIGURE_OUTPUT_DIR is not None
            else repo_root() / "figures" / "sis_langevin"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "figure4_sis_variance_power_law.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def plot_figure5() -> None:
    available, missing = collect_figure5_inputs()

    print()
    print("Figure 5 input check")
    print("--------------------")
    for item in available:
        print(
            f"[ok]      col={item['col']} display_N={item['display_N']:g} "
            f"beta={item['beta']:g}: {item['analysis_path']}"
        )
    for item in missing:
        print(
            f"[missing] col={item['col']} display_N={item['display_N']:g} "
            f"beta={item['beta']:g}: {item['analysis_path']}"
        )

    if missing:
        raise FileNotFoundError(
            "Cannot plot Figure 5 until all Langevin analysis outputs exist."
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 3.6),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    subplot_labels = ("a", "b", "c")

    for item in available:
        ax = axes[item["col"]]
        series = load_variance_series(item["analysis_path"], VARIANCE_SCALE)
        time_grid = series["time_grid"]

        if FIGURE5_T_MAX_PLOT is None:
            plot_mask = np.ones_like(time_grid, dtype=bool)
        else:
            plot_mask = time_grid <= FIGURE5_T_MAX_PLOT

        marker_mask = np.zeros_like(plot_mask, dtype=bool)
        marker_indices = np.flatnonzero(plot_mask)[::FIGURE5_SIM_MARK_EVERY]
        marker_mask[marker_indices] = True

        ax.plot(
            time_grid[marker_mask],
            series["sim_var"][marker_mask],
            linestyle="none",
            marker="x",
            markersize=5,
            markeredgewidth=1.2,
            color="gray",
            label="Gillespie",
        )
        ax.plot(
            time_grid[plot_mask],
            series["ame_langevin_var"][plot_mask],
            linewidth=1.0,
            color="k",
            label="Langevin",
        )

        if SHOW_SIM_DRIVEN_LANGEVIN:
            ax.plot(
                time_grid[plot_mask],
                series["sim_driven_var"][plot_mask],
                linewidth=1.6,
                linestyle="--",
                color="r",
                label="simulation-driven Langevin",
            )

        ax.set_title(rf"$N={item['display_N']:g}$")
        ax.set_xlabel(rf"$t$" + "\n" + rf"({subplot_labels[item['col']]})")
        ax.grid(False)

    ylabel = (
        r"$\mathrm{Var}(s)$" if VARIANCE_SCALE == "fraction" else r"$\mathrm{Var}(S)$"
    )
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.tight_layout()

    if SAVE_FIGURES:
        output_dir = (
            Path(FIGURE_OUTPUT_DIR)
            if FIGURE_OUTPUT_DIR is not None
            else repo_root() / "figures" / "sis_langevin"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "figure5_sis_variance_size_sweep.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[saved] {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


def main() -> None:
    plot_figure1()
    plot_figure2()
    if PLOT_FIGURE3:
        plot_figure3()
    if PLOT_FIGURE4:
        plot_figure4()
    if PLOT_FIGURE5:
        plot_figure5()


if __name__ == "__main__":
    main()
