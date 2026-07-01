#!/usr/bin/env python3
"""
Compare SIS simulation variance with the local/non-local closure approximation.

This script uses Eq. (15) from the Biljeske notes,

    d Var(S)/dt = beta <[SI]> - 2 beta Cov(S,[SI])
                  + gamma <I> - 2 gamma Var(S),

with the infection/covariance part approximated as in the SI closure-1
calculation in Ekk_tests_v4s.py. Quantities are normalized by N^2 when plotted
as Var(s), s = S/N.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUN_ID = None  # set to None to auto-detect latest run
PARAMETER_SUBDIR = None  # e.g. "beta_0p5_gamma_1p0"
BETA_OVERRIDE = None
GAMMA_OVERRIDE = None
T_MAX_PLOT = 50.0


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
                "Set PARAMETER_SUBDIR explicitly before running diagnostics.\n"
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


def get_scalar_metadata(
    data: np.lib.npyio.NpzFile, key: str, override: float | None
) -> float:
    if key in data.files:
        return float(np.asarray(data[key]).item())
    if override is not None:
        return float(override)
    raise ValueError(
        f"Could not determine {key}. This curves file does not contain {key} "
        f"metadata; set {key.upper()}_OVERRIDE manually for old runs."
    )


def style_axis(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    title: str,
    *,
    legend: bool = True,
) -> None:
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="both", which="major", labelsize=15)
    if legend:
        ax.legend(fontsize=13)
    ax.grid(True, alpha=0.3)


def finish_figure(
    fig,
    filename: str,
    *,
    save_figures: bool,
    output_dir: Path | None,
    tight_layout: bool = True,
) -> None:
    if tight_layout:
        fig.tight_layout()

    if save_figures:
        if output_dir is None:
            output_dir = repo_root() / "figures" / "sis_diagnostics"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / filename
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"[info] saved figure: {output_path}")

    plt.show()


def load_graph_stats(
    graph: np.lib.npyio.NpzFile, k_max_global: int
) -> dict[str, np.ndarray | float | int]:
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

    n_vertices = int(graph["N_vertices_in_LCC"])
    v1 = np.asarray(graph["v1_sorted"], dtype=np.int64)
    v2 = np.asarray(graph["v2_sorted_by_v1"], dtype=np.int64)

    deg = np.zeros(n_vertices, dtype=np.int64)
    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    k_max_real = int(deg.max())
    if k_max_real > k_max_global:
        raise ValueError(
            f"Graph has max degree {k_max_real}, but curves only support "
            f"k <= {k_max_global}"
        )

    k_values = np.arange(k_max_global + 1, dtype=np.int64)
    n_k = np.bincount(deg, minlength=k_max_global + 1).astype(float)
    Pk = n_k / n_vertices
    populated = Pk > 0
    total_edges = float(len(v1))
    total_wedges = float(np.sum(n_k * (k_values * (k_values - 1) / 2.0)))
    mean_k = float(np.sum(n_k * k_values) / n_vertices)

    return {
        "N": n_vertices,
        "v1": v1,
        "v2": v2,
        "deg": deg,
        "k_values": k_values,
        "n_k": n_k,
        "Pk": Pk,
        "populated": populated,
        "total_edges": total_edges,
        "total_wedges": total_wedges,
        "mean_k": mean_k,
        "k_max_real": k_max_real,
        "k_max_global": k_max_global,
    }


def compute_phi_fields(mean_skm: np.ndarray, mean_ikm: np.ndarray, Pk: np.ndarray):
    phi_s_k_m = np.zeros_like(mean_skm, dtype=float)
    phi_i_k_m = np.zeros_like(mean_ikm, dtype=float)

    np.divide(mean_skm, Pk[None, :, None], out=phi_s_k_m, where=(Pk[None, :, None] > 0))
    np.divide(mean_ikm, Pk[None, :, None], out=phi_i_k_m, where=(Pk[None, :, None] > 0))

    phi_s_k = np.sum(phi_s_k_m, axis=2)
    phi_i_k = np.sum(phi_i_k_m, axis=2)

    return phi_s_k_m, phi_i_k_m, phi_s_k, phi_i_k


def compute_m_moments(phi_s_k_m: np.ndarray, phi_i_k_m: np.ndarray):
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)

    m_grid = m_vals[None, None, :]
    mbar_grid = k_vals[None, :, None] - m_grid

    m_phi_s_k = np.sum(m_grid * phi_s_k_m, axis=2)
    m_phi_i_k = np.sum(m_grid * phi_i_k_m, axis=2)
    mbar_phi_s_k = np.sum(mbar_grid * phi_s_k_m, axis=2)
    mbar_phi_i_k = np.sum(mbar_grid * phi_i_k_m, axis=2)

    return m_phi_s_k, m_phi_i_k, mbar_phi_s_k, mbar_phi_i_k


def compute_wedge_counts(n_k: np.ndarray, phi_s_k_m: np.ndarray, phi_i_k_m: np.ndarray):
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)
    m_grid = m_vals[None, None, :]
    mbar_grid = k_vals[None, :, None] - m_grid

    binom_mbar_2 = np.where(mbar_grid >= 2, mbar_grid * (mbar_grid - 1) / 2.0, 0.0)
    binom_m_2 = np.where(m_grid >= 2, m_grid * (m_grid - 1) / 2.0, 0.0)
    m_mbar = m_grid * mbar_grid

    SSS = np.sum(n_k[None, :, None] * phi_s_k_m * binom_mbar_2, axis=(1, 2))
    SSI = np.sum(n_k[None, :, None] * phi_s_k_m * m_mbar, axis=(1, 2))
    ISI = np.sum(n_k[None, :, None] * phi_s_k_m * binom_m_2, axis=(1, 2))
    SIS = np.sum(n_k[None, :, None] * phi_i_k_m * binom_mbar_2, axis=(1, 2))
    SII = np.sum(n_k[None, :, None] * phi_i_k_m * m_mbar, axis=(1, 2))
    III = np.sum(n_k[None, :, None] * phi_i_k_m * binom_m_2, axis=(1, 2))

    return SSS, SSI, ISI, SIS, SII, III


def compute_local_SI_contribution(
    phi_s_k: np.ndarray,
    phi_s_k_m: np.ndarray,
    m_phi_s_k: np.ndarray,
    mbar_phi_i_k: np.ndarray,
    n_k: np.ndarray,
    n_vertices: int,
    mean_k: float,
    include_infected_endpoint_same_node: bool,
) -> np.ndarray:
    T, K, _ = phi_s_k_m.shape
    k_vals = np.arange(K)

    SI_denom = np.sum(n_k[None, :] * m_phi_s_k, axis=1)
    SI_Sside = n_k[None, :] * m_phi_s_k
    SI_Iside = n_k[None, :] * mbar_phi_i_k

    SI_kS_kI = np.zeros((T, K, K), dtype=float)
    np.divide(
        SI_Sside[:, :, None] * SI_Iside[:, None, :],
        SI_denom[:, None, None],
        out=SI_kS_kI,
        where=(SI_denom[:, None, None] > 0),
    )

    kS_grid = k_vals[:, None, None]
    kI_grid = k_vals[None, :, None]
    k_grid = k_vals[None, None, :]

    delta_kS_k = (kS_grid == k_grid).astype(float)
    degree_k_stub_frac = (n_k[None, None, :] * k_grid) / (n_vertices * mean_k)

    neighbor_to_S = np.maximum((kS_grid - 1) * degree_k_stub_frac, 0.0)
    neighbor_to_I = np.maximum((kI_grid - 1) * degree_k_stub_frac, 0.0)

    local_pos = delta_kS_k + neighbor_to_S + neighbor_to_I
    if include_infected_endpoint_same_node:
        delta_kI_k = (kI_grid == k_grid).astype(float)
        local_pos = local_pos + delta_kI_k

    return np.sum(
        SI_kS_kI[:, :, :, None] * local_pos[None, :, :, :] * phi_s_k[:, None, None, :],
        axis=(1, 2, 3),
    )


def compute_si_closure_infection_part(
    beta: float,
    n_vertices: int,
    local_contribution_S_SI: np.ndarray,
    SI: np.ndarray,
    SIS: np.ndarray,
    SSI: np.ndarray,
) -> np.ndarray:
    dvar_S_dt = (
        2 * beta * local_contribution_S_SI - beta * SI - 4 * beta * SIS - 2 * beta * SSI
    )
    return dvar_S_dt / (n_vertices**2)


def integrate_linear_variance_ode(
    time_grid: np.ndarray,
    forcing: np.ndarray,
    gamma: float,
    initial_var_s: float,
) -> np.ndarray:
    var_s = np.empty_like(forcing, dtype=float)
    var_s[0] = initial_var_s

    for idx in range(1, len(time_grid)):
        dt = time_grid[idx] - time_grid[idx - 1]
        prev_rhs = forcing[idx - 1] - 2 * gamma * var_s[idx - 1]
        predictor = var_s[idx - 1] + dt * prev_rhs
        curr_rhs = forcing[idx] - 2 * gamma * predictor
        var_s[idx] = var_s[idx - 1] + 0.5 * dt * (prev_rhs + curr_rhs)

    return var_s


def run_checks(
    graph_stats: dict[str, np.ndarray | float | int],
    curves: np.lib.npyio.NpzFile,
    phi_s_k: np.ndarray,
    phi_i_k: np.ndarray,
    SI: np.ndarray,
    SI_from_I: np.ndarray,
    SS: np.ndarray,
    II: np.ndarray,
    wedges: tuple[np.ndarray, ...],
) -> None:
    time_grid = curves["time_grid"]
    mean_fractions = curves["mean_fractions"]
    var_fractions = curves["var_fractions"]
    total_edges = float(graph_stats["total_edges"])
    total_wedges = float(graph_stats["total_wedges"])
    populated = graph_stats["populated"]

    print("[checks]")
    print(f"  max |s+i-1|: {np.max(np.abs(mean_fractions.sum(axis=1) - 1.0)):.6e}")
    print(
        f"  max |Var(s)-Var(i)|: {np.max(np.abs(var_fractions[:, 0] - var_fractions[:, 1])):.6e}"
    )
    print(
        f"  max |phi_s+phi_i-1|: {np.max(np.abs(phi_s_k[:, populated] + phi_i_k[:, populated] - 1.0)):.6e}"
    )
    print(f"  max |SI from S - SI from I|: {np.max(np.abs(SI - SI_from_I)):.6e}")
    print(f"  max |SS+SI+II-E|: {np.max(np.abs(SS + SI + II - total_edges)):.6e}")
    if total_wedges > 0:
        wedge_fraction = sum(wedges) / total_wedges
        print(
            f"  max |all wedge fractions - 1|: {np.max(np.abs(wedge_fraction - 1.0)):.6e}"
        )
    print(f"  time grid strictly increasing: {bool(np.all(np.diff(time_grid) > 0))}")


def plot_comparisons(
    time_grid: np.ndarray,
    var_s_sim: np.ndarray,
    dvar_s_dt_sim: np.ndarray,
    dvar_exact_sim_rhs: np.ndarray | None,
    dvar_closure_excluding_with_sim_var: np.ndarray,
    dvar_closure_with_sim_var: np.ndarray,
    var_integrated_excluding: np.ndarray,
    var_integrated_including: np.ndarray,
    infection_cov_closure_excluding: np.ndarray,
    infection_cov_closure_including: np.ndarray,
    exact_infection_covariance: np.ndarray | None,
    recovery_with_sim_var: np.ndarray,
    n_vertices: int,
    mean_k: float,
    n_processes: int,
) -> None:
    plot_mask = time_grid <= T_MAX_PLOT
    title_suffix = (
        rf"$N={n_vertices}$, $\langle k\rangle={mean_k:.3g}$, $N_r={n_processes}$"
    )

    plt.figure(figsize=(10, 6))
    plt.plot(
        time_grid[plot_mask],
        var_integrated_excluding[plot_mask],
        linewidth=3,
        color="tab:blue",
        label="integrated SIS closure: excluding infected endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        var_integrated_including[plot_mask],
        linewidth=3,
        linestyle="--",
        color="tab:blue",
        label="integrated SIS closure: including infected endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        var_s_sim[plot_mask],
        linewidth=3,
        color="tab:orange",
        label="simulation",
    )
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel(r"$\mathrm{Var}(s)$", fontsize=18)
    plt.title(
        "SIS closure integrated vs simulation Var(s)\n" + title_suffix, fontsize=18
    )
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(
        time_grid[plot_mask],
        dvar_closure_excluding_with_sim_var[plot_mask],
        linewidth=3,
        color="tab:blue",
        label="SIS closure: excluding infected endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        dvar_closure_with_sim_var[plot_mask],
        linewidth=3,
        linestyle="--",
        color="tab:blue",
        label="SIS closure: including infected endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        dvar_s_dt_sim[plot_mask],
        linewidth=3,
        color="tab:orange",
        label=r"simulation: numerical $d\mathrm{Var}(s)/dt$",
    )
    if dvar_exact_sim_rhs is not None:
        plt.plot(
            time_grid[plot_mask],
            dvar_exact_sim_rhs[plot_mask],
            linewidth=2.5,
            color="tab:green",
            label="simulation: exact Eq. (15) RHS",
        )
    plt.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
    plt.title("SIS closure vs simulation for dVar(s)/dt\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.plot(
        time_grid[plot_mask],
        infection_cov_closure_excluding[plot_mask],
        linewidth=3,
        color="tab:blue",
        label="infection/covariance contribution, excluding endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        infection_cov_closure_including[plot_mask],
        linewidth=3,
        linestyle="--",
        color="tab:blue",
        label="infection/covariance contribution, including endpoint",
    )
    plt.plot(
        time_grid[plot_mask],
        recovery_with_sim_var[plot_mask],
        linewidth=3,
        color="tab:orange",
        label="recovery contribution using simulation Var(s)",
    )
    if exact_infection_covariance is not None:
        plt.plot(
            time_grid[plot_mask],
            exact_infection_covariance[plot_mask],
            linewidth=2.5,
            color="tab:green",
            label="exact simulation infection/covariance contribution",
        )
    plt.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
    plt.xlabel(r"$t$", fontsize=18)
    plt.ylabel(r"contribution to $d\mathrm{Var}(s)/dt$", fontsize=18)
    plt.title("SIS closure contribution breakdown\n" + title_suffix, fontsize=18)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.show()


def plot_sis_diagnostics(
    time_grid: np.ndarray,
    mean_fractions: np.ndarray,
    var_s_sim: np.ndarray,
    var_integrated_including: np.ndarray,
    dvar_s_dt_sim: np.ndarray,
    dvar_exact_sim_rhs: np.ndarray | None,
    dvar_closure_with_sim_var: np.ndarray,
    closure_covariance_including: np.ndarray,
    exact_infection_term: np.ndarray | None,
    exact_covariance_term: np.ndarray | None,
    exact_recovery_count_term: np.ndarray | None,
    exact_recovery_damping_term: np.ndarray | None,
    forcing_closure_including: np.ndarray,
    gamma: float,
    save_figures: bool = False,
    output_dir: Path | None = None,
) -> None:
    plot_mask = time_grid <= T_MAX_PLOT

    # LaTeX preamble
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern"],
            "axes.titlesize": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        }
    )

    # Plot: fraction of infected and susceptible nodes over time.
    s_mean = mean_fractions[:, 0]  # Fraction of susceptible nodes
    i_mean = mean_fractions[:, 1]  # Fraction of infected nodes

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time_grid, s_mean, linewidth=1.5, label=r"$s(t)$")
    ax.plot(time_grid, i_mean, linewidth=1.5, label=r"$i(t)$")
    style_axis(
        ax,
        r"$t$",
        r"Fraction",
        "Fraction of susceptible and infected nodes over time",
    )
    finish_figure(
        fig,
        "sis_fractions.png",
        save_figures=save_figures,
        output_dir=output_dir,
    )

    # Plot: numerical dVar(s)/dt from simulation vs exact RHS from simulation.
    if dvar_exact_sim_rhs is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(
            time_grid[plot_mask],
            dvar_s_dt_sim[plot_mask],
            linewidth=1,
            color="tab:orange",
            label=r"numerical $d\mathrm{Var}(s)/dt$ from simulation",
        )
        ax.plot(
            time_grid[plot_mask],
            dvar_exact_sim_rhs[plot_mask],
            linewidth=1.5,
            color="tab:green",
            label="exact RHS from simulation",
        )
        ax.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
        style_axis(
            ax,
            r"$t$",
            r"$d\mathrm{Var}(s)/dt$",
            "Consistency check: numerical dVar(s)/dt vs exact RHS from simulation",
        )
        finish_figure(
            fig,
            "sis_dvar_consistency.png",
            save_figures=save_figures,
            output_dir=output_dir,
        )

    # Plot term decomposition of the exact empirical RHS:
    # beta <SI>/N^2, -2 beta Cov(S,SI)/N^2, gamma <I>/N^2,
    # and -2 gamma Var(s).
    # All quantitites are computed from the simulation data.
    if all(
        term is not None
        for term in (
            exact_infection_term,
            exact_covariance_term,
            exact_recovery_count_term,
            exact_recovery_damping_term,
        )
    ):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(
            time_grid[plot_mask],
            exact_infection_term[plot_mask],
            linewidth=1.5,
            color="tab:blue",
            label=r"$\beta\langle[SI]\rangle/N^2$",
        )
        ax.plot(
            time_grid[plot_mask],
            exact_covariance_term[plot_mask],
            linewidth=1.5,
            color="tab:purple",
            label=r"$-2\beta\,\mathrm{Cov}(S,[SI])/N^2$",
        )
        ax.plot(
            time_grid[plot_mask],
            exact_recovery_count_term[plot_mask],
            linewidth=1.5,
            color="tab:green",
            label=r"$\gamma\langle I\rangle/N^2$",
        )
        ax.plot(
            time_grid[plot_mask],
            exact_recovery_damping_term[plot_mask],
            linewidth=1.5,
            color="tab:red",
            label=r"$-2\gamma\,\mathrm{Var}(S)/N^2$",
        )
        # plt.plot(
        #     time_grid[plot_mask],
        #     infection_cov_closure_including[plot_mask],
        #     linewidth=2,
        #     linestyle="--",
        #     color="tab:gray",
        #     label="closure infection/covariance contribution",
        # )
        ax.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
        style_axis(
            ax,
            r"$t$",
            r"contribution to $d\mathrm{Var}(s)/dt$",
            "Exact empirical RHS term decomposition",
        )
        finish_figure(
            fig,
            "sis_exact_rhs_terms.png",
            save_figures=save_figures,
            output_dir=output_dir,
        )

    # Plot: empirical covariance contribution versus the closure covariance contribution.
    # Compare -2 beta Cov_sim(S,[SI])/N^2 vs
    # -2 beta Cov_closure(S,[SI])/N^2.
    if exact_covariance_term is not None:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(
            time_grid[plot_mask],
            exact_covariance_term[plot_mask],
            linewidth=1.5,
            color="tab:orange",
            label=r"$-2\beta\,\mathrm{Cov}_{sim}(S,[SI])/N^2$",
        )
        ax1.plot(
            time_grid[plot_mask],
            closure_covariance_including[plot_mask],
            linewidth=1.5,
            color="tab:blue",
            label=r"$-2\beta\,\mathrm{Cov}_{cl}(S,[SI])/N^2$",
        )

        style_axis(
            ax1,
            r"$t$",
            r"covariance contribution to $d\mathrm{Var}(s)/dt$",
            "Exact vs closure covariance contribution",
        )
        finish_figure(
            fig,
            "sis_covariance_comparison.png",
            save_figures=save_figures,
            output_dir=output_dir,
        )
    else:
        print(
            "[warn] skipping exact-vs-closure covariance plot: "
            "exact_covariance_term is unavailable. "
            "Re-run the simulation with cov_S_SI_edges saved."
        )

    # Plot: RHS diagnostic using closure covariance, but empirical Var(s) from simulation.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        time_grid[plot_mask],
        dvar_closure_with_sim_var[plot_mask],
        linewidth=1.5,
        color="tab:blue",
        label="SIS closure: closure covariance + simulation Var(s)",
    )
    ax.plot(
        time_grid[plot_mask],
        dvar_s_dt_sim[plot_mask],
        linewidth=1.5,
        color="tab:orange",
        label=r"simulation: numerical $d\mathrm{Var}(s)/dt$",
    )
    ax.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
    style_axis(
        ax,
        r"$t$",
        r"$d\mathrm{Var}(s)/dt$",
        "Closure diagnostic: closure covariance + simulation Var(s)",
    )
    finish_figure(
        fig,
        "sis_closure_diagnostic.png",
        save_figures=save_figures,
        output_dir=output_dir,
    )

    # Plot: Integrated SIS closure Var(s) and dVar(s)/dt diagnostics side by side.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 4.8))

    ax1.plot(
        time_grid[plot_mask],
        var_integrated_including[plot_mask],
        linewidth=1.5,
        color="tab:blue",
        label="integrated SIS closure",
    )
    ax1.plot(
        time_grid[plot_mask],
        var_s_sim[plot_mask],
        linewidth=1.5,
        color="tab:orange",
        label="simulation",
    )
    style_axis(
        ax1,
        r"$t$",
        r"$\mathrm{Var}(s)$",
        "SIS closure integrated vs simulation Var(s)",
    )
    ax1.text(
        -0.20,
        1.10,
        "(a)",
        transform=ax1.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
    )

    ax2.plot(
        time_grid[plot_mask],
        dvar_s_dt_sim[plot_mask],
        linewidth=1.5,
        color="tab:orange",
        label=r"simulation: numerical $d\mathrm{Var}(s)/dt$",
    )
    dvar_closure_with_integrated_var = (
        forcing_closure_including[plot_mask]
        - 2 * gamma * var_integrated_including[plot_mask]
    )
    ax2.plot(
        time_grid[plot_mask],
        dvar_closure_with_integrated_var,
        linewidth=1.5,
        color="tab:blue",
        label=r"SIS closure: $\mathrm{Cov}_{cl}(s) + \mathrm{Var}_{cl}(s)$",
    )
    ax2.axhline(0.0, linestyle=":", linewidth=1.5, color="black")
    style_axis(
        ax2,
        r"$t$",
        r"$d\mathrm{Var}(s)/dt$",
        "SIS closure vs simulation for dVar(s)/dt",
    )
    ax2.text(
        -0.20,
        1.10,
        "(b)",
        transform=ax2.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="left",
    )

    fig.subplots_adjust(wspace=0.32)
    finish_figure(
        fig,
        "sis_closure_integrated_dvar.png",
        save_figures=save_figures,
        output_dir=output_dir,
        tight_layout=False,
    )


def main() -> None:
    # run_dir = Path(RUN_DIR) if RUN_DIR is not None else find_latest_sis_run()
    run_dir = (
        find_latest_sis_run()
        if RUN_ID is None
        else repo_root() / "simulation_outputs" / "00_sim_SIS" / RUN_ID
    )
    search_dir = resolve_parameter_dir(run_dir)
    graph_path = find_first_npz(search_dir, "Graphs", "graph_")
    curves_path = find_first_npz(search_dir, "Curves", "curves_")

    print(f"[info] run: {run_dir}")
    print(f"[info] parameter dir: {search_dir}")
    print(f"[info] graph: {graph_path}")
    print(f"[info] curves: {curves_path}")

    with np.load(graph_path) as graph, np.load(curves_path) as curves:
        check_required_keys(
            "curves",
            curves,
            (
                "N_vertices_in_LCC",
                "N_processes",
                "time_grid",
                "mean_fractions",
                "var_fractions",
                "mean_skm",
                "mean_ikm",
            ),
        )

        beta = get_scalar_metadata(curves, "beta", BETA_OVERRIDE)
        gamma = get_scalar_metadata(curves, "gamma", GAMMA_OVERRIDE)
        print(f"[info] beta={beta}, gamma={gamma}")

        mean_skm = curves["mean_skm"]
        mean_ikm = curves["mean_ikm"]
        if mean_skm.shape != mean_ikm.shape:
            raise ValueError(
                f"mean_skm shape {mean_skm.shape} does not match "
                f"mean_ikm shape {mean_ikm.shape}"
            )

        k_max_global = mean_skm.shape[1] - 1
        graph_stats = load_graph_stats(graph, k_max_global)
        n_vertices = int(graph_stats["N"])
        n_k = graph_stats["n_k"]
        Pk = graph_stats["Pk"]
        mean_k = float(graph_stats["mean_k"])

        time_grid = curves["time_grid"]
        mean_fractions = curves["mean_fractions"]
        var_s_sim = curves["var_fractions"][:, 0]
        dvar_s_dt_sim = np.gradient(var_s_sim, time_grid)

        phi_s_k_m, phi_i_k_m, phi_s_k, phi_i_k = compute_phi_fields(
            mean_skm, mean_ikm, Pk
        )
        m_phi_s_k, m_phi_i_k, mbar_phi_s_k, mbar_phi_i_k = compute_m_moments(
            phi_s_k_m, phi_i_k_m
        )

        SS = 0.5 * np.sum(n_k[None, :] * mbar_phi_s_k, axis=1)
        SI = np.sum(n_k[None, :] * m_phi_s_k, axis=1)
        SI_from_I = np.sum(n_k[None, :] * mbar_phi_i_k, axis=1)
        II = 0.5 * np.sum(n_k[None, :] * m_phi_i_k, axis=1)

        wedges = compute_wedge_counts(n_k, phi_s_k_m, phi_i_k_m)
        _, SSI, _, SIS, _, _ = wedges

        local_excluding = compute_local_SI_contribution(
            phi_s_k,
            phi_s_k_m,
            m_phi_s_k,
            mbar_phi_i_k,
            n_k,
            n_vertices,
            mean_k,
            include_infected_endpoint_same_node=False,
        )
        local_including = compute_local_SI_contribution(
            phi_s_k,
            phi_s_k_m,
            m_phi_s_k,
            mbar_phi_i_k,
            n_k,
            n_vertices,
            mean_k,
            include_infected_endpoint_same_node=True,
        )

        infection_cov_closure_excluding = compute_si_closure_infection_part(
            beta, n_vertices, local_excluding, SI, SIS, SSI
        )
        infection_cov_closure_including = compute_si_closure_infection_part(
            beta, n_vertices, local_including, SI, SIS, SSI
        )

        # Compute closure covariance. Used for plot_sis_diagnostics.
        closure_covariance_including = (
            infection_cov_closure_including - beta * SI / (n_vertices**2)
        )

        mean_I = n_vertices * mean_fractions[:, 1]
        recovery_forcing = gamma * mean_I / (n_vertices**2)
        recovery_with_sim_var = recovery_forcing - 2 * gamma * var_s_sim

        dvar_exact_sim_rhs = None
        exact_infection_covariance = None
        exact_infection_term = None
        exact_covariance_term = None
        exact_recovery_count_term = None
        exact_recovery_damping_term = None
        if all(key in curves.files for key in ("mean_SI_edges", "cov_S_SI_edges")):
            mean_SI_edges = curves["mean_SI_edges"]
            cov_S_SI_edges = curves["cov_S_SI_edges"]

            exact_infection_term = beta * mean_SI_edges / (n_vertices**2)
            exact_covariance_term = -2 * beta * cov_S_SI_edges / (n_vertices**2)
            exact_recovery_count_term = recovery_forcing
            exact_recovery_damping_term = -2 * gamma * var_s_sim
            exact_infection_covariance = exact_infection_term + exact_covariance_term
            dvar_exact_sim_rhs = exact_infection_covariance + recovery_with_sim_var

            print(
                "  max |SI reconstructed - saved mean_SI_edges|: "
                f"{np.max(np.abs(SI - mean_SI_edges)):.6e}"
            )
            print(
                "  max |exact Eq. (15) RHS - numerical derivative|: "
                f"{np.max(np.abs(dvar_exact_sim_rhs - dvar_s_dt_sim)):.6e}"
            )
        else:
            print(
                "[warn] exact covariance keys not found; skipping exact Eq. (15) RHS. "
                "Re-run simulations with patched sim_unit_undirected.py."
            )

        dvar_closure_excluding_with_sim_var = (
            infection_cov_closure_excluding + recovery_with_sim_var
        )
        dvar_closure_with_sim_var = (
            infection_cov_closure_including + recovery_with_sim_var
        )

        forcing_closure_excluding = infection_cov_closure_excluding + recovery_forcing
        forcing_closure_including = infection_cov_closure_including + recovery_forcing
        var_integrated_excluding = integrate_linear_variance_ode(
            time_grid, forcing_closure_excluding, gamma, initial_var_s=var_s_sim[0]
        )
        var_integrated_including = integrate_linear_variance_ode(
            time_grid, forcing_closure_including, gamma, initial_var_s=var_s_sim[0]
        )

        run_checks(
            graph_stats,
            curves,
            phi_s_k,
            phi_i_k,
            SI,
            SI_from_I,
            SS,
            II,
            wedges,
        )

        print("[summary]")
        print(
            f"  peak simulation Var(s): {np.max(var_s_sim):.6e} at t={time_grid[np.argmax(var_s_sim)]:.6g}"
        )
        print(
            f"  peak closure Var(s), excluding endpoint: {np.max(var_integrated_excluding):.6e}"
        )
        print(
            f"  peak closure Var(s), including endpoint: {np.max(var_integrated_including):.6e}"
        )
        print(f"  peak simulation dVar(s)/dt: {np.max(dvar_s_dt_sim):.6e}")
        if dvar_exact_sim_rhs is not None:
            print(f"  peak exact simulation RHS: {np.max(dvar_exact_sim_rhs):.6e}")
        print(
            f"  peak closure dVar(s)/dt, excluding endpoint: {np.max(dvar_closure_excluding_with_sim_var):.6e}"
        )
        print(
            f"  peak closure dVar(s)/dt, including endpoint: {np.max(dvar_closure_with_sim_var):.6e}"
        )

        # plot_comparisons(
        #     time_grid,
        #     var_s_sim,
        #     dvar_s_dt_sim,
        #     dvar_exact_sim_rhs,
        #     dvar_closure_excluding_with_sim_var,
        #     dvar_closure_with_sim_var,
        #     var_integrated_excluding,
        #     var_integrated_including,
        #     infection_cov_closure_excluding,
        #     infection_cov_closure_including,
        #     exact_infection_covariance,
        #     recovery_with_sim_var,
        #     n_vertices,
        #     mean_k,
        #     int(curves["N_processes"]),
        # )

        plot_sis_diagnostics(
            time_grid,
            mean_fractions,
            var_s_sim,
            var_integrated_including,
            dvar_s_dt_sim,
            dvar_exact_sim_rhs,
            dvar_closure_with_sim_var,
            closure_covariance_including,
            exact_infection_term,
            exact_covariance_term,
            exact_recovery_count_term,
            exact_recovery_damping_term,
            forcing_closure_including,
            gamma,
            save_figures=False,
        )


if __name__ == "__main__":
    main()
