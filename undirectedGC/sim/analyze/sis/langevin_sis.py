import argparse
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
import os
import time

DEFAULT_RUN_ID = "SISsimUNDIRECTED2026_06_23_082728"
DEFAULT_PARAMETER_SUBDIR = "beta_1p0_gamma_1p0"
DEFAULT_GRAPH_OUTPUT_SUBDIR = None

DEFAULT_BETA = 1.0
DEFAULT_GAMMA = 1.0
DEFAULT_PLOT_T_MAX = 8.0
DEFAULT_SAVE_ANALYSIS_OUTPUT = True
DEFAULT_SAVE_FIGURES = False
DEFAULT_SHOW_PLOTS = True

DEFAULT_LMBD = 10.0
DEFAULT_KMIN = 3
DEFAULT_KMAX = 20
DEFAULT_N = 1000

DEFAULT_INSTANCE_NUM = 0
DEFAULT_N_PROCESSES = 100
DEFAULT_N_TIME_POINTS = 300
DEFAULT_N_WORKERS = 8
DEFAULT_C0_SOURCE = "full-process"


def optional_float(value: str) -> float | None:
    if value.lower() in {"none", "null"}:
        return None
    return float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3-variable SIS Langevin variance analysis."
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--parameter-subdir", default=DEFAULT_PARAMETER_SUBDIR)
    parser.add_argument("--graph-output-subdir", default=DEFAULT_GRAPH_OUTPUT_SUBDIR)

    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--plot-t-max", type=optional_float, default=DEFAULT_PLOT_T_MAX)

    parser.add_argument("--lmbd", "--lambda", dest="lmbd", type=float, default=DEFAULT_LMBD)
    parser.add_argument("--kmin", type=int, default=DEFAULT_KMIN)
    parser.add_argument("--kmax", type=int, default=DEFAULT_KMAX)
    parser.add_argument("--N", type=int, default=DEFAULT_N)

    parser.add_argument("--instance-num", type=int, default=DEFAULT_INSTANCE_NUM)
    parser.add_argument("--n-processes", type=int, default=DEFAULT_N_PROCESSES)
    parser.add_argument("--n-time-points", type=int, default=DEFAULT_N_TIME_POINTS)
    parser.add_argument("--n-workers", type=int, default=DEFAULT_N_WORKERS)

    parser.add_argument(
        "--save-analysis-output",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SAVE_ANALYSIS_OUTPUT,
    )
    parser.add_argument(
        "--save-figures",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SAVE_FIGURES,
    )
    parser.add_argument(
        "--show-plots",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SHOW_PLOTS,
    )
    parser.add_argument(
        "--use-empirical-c0",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Deprecated compatibility flag. "
            "--use-empirical-c0 selects --c0-source full-process; "
            "--no-use-empirical-c0 selects --c0-source analytical."
        ),
    )
    parser.add_argument(
        "--c0-source",
        choices=("analytical", "initial-conditions", "full-process"),
        default=DEFAULT_C0_SOURCE,
        help=(
            "Source for the initial covariance C0. "
            "'analytical' does not load empirical snapshots; "
            "'initial-conditions' uses InitialConditions/*.npz t=0 vertex states; "
            "'full-process' uses FullProcess trajectories."
        ),
    )

    return parser.parse_args()


args = parse_args()

SHOW_PLOTS = args.show_plots

import matplotlib

if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from langevin_loaders import *

# ============================================================
# ============================================================
# choose graph / simulation
# ============================================================
# ============================================================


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


def resolve_run_dir(run_id_or_path: str | Path | None) -> Path:
    if run_id_or_path is None:
        return find_latest_sis_run()

    run_path = Path(run_id_or_path).expanduser()
    if run_path.is_absolute():
        return run_path

    return repo_root() / "simulation_outputs" / "00_sim_SIS" / run_path


def resolve_parameter_dir(run_dir: Path, parameter_subdir: str | None) -> Path:
    if parameter_subdir is not None:
        parameter_dir = run_dir / parameter_subdir
        if not parameter_dir.exists():
            raise FileNotFoundError(f"Missing parameter directory: {parameter_dir}")
        return parameter_dir

    parameter_dirs = sorted(
        path
        for path in run_dir.iterdir()
        if path.is_dir() and path.name.startswith("beta_")
    )

    if len(parameter_dirs) == 0:
        return run_dir

    if len(parameter_dirs) == 1:
        return parameter_dirs[0]

    choices = "\n".join(f"  - {path.name}" for path in parameter_dirs)
    raise ValueError(
        "This SIS run contains multiple beta/gamma parameter directories. "
        f"Set PARAMETER_SUBDIR explicitly.\nAvailable parameter folders:\n{choices}"
    )


def resolve_unique_analysis_dir(
    parameter_dir: Path,
    leaf_name: str,
    graph_output_subdir: str | None = None,
) -> Path:
    if graph_output_subdir is not None:
        candidate = parameter_dir / graph_output_subdir / leaf_name
        if not candidate.exists():
            raise FileNotFoundError(f"Missing {leaf_name} directory: {candidate}")
        return candidate

    matches = sorted(
        path for path in parameter_dir.glob(f"**/{leaf_name}") if path.is_dir()
    )
    if len(matches) == 0:
        raise FileNotFoundError(f"No {leaf_name} directory found under {parameter_dir}")

    if len(matches) > 1:
        choices = "\n".join(
            f"  - {path.relative_to(parameter_dir)}" for path in matches
        )
        raise ValueError(
            f"Found multiple {leaf_name} directories. Set GRAPH_OUTPUT_SUBDIR explicitly."
            f"\nAvailable choices:\n{choices}"
        )

    return matches[0]


def resolve_ame_dir(run_dir: Path, parameter_dir: Path, graph_name: str) -> Path:
    """Resolve AME output location, accepting current and older folder layouts."""

    candidates = [
        parameter_dir / "AME" / graph_name,
        run_dir / "AME" / graph_name,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    choices = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Missing AME directory. Checked the current parameter-specific layout "
        f"and the older run-level layout:\n{choices}"
    )


def find_initial_conditions_path(
    initial_conditions_dir: Path,
    instance_tag: str,
    n_processes: int,
) -> Path:
    """Find the initial-vertex-state snapshot file for one instance/process count."""

    initial_conditions_dir = Path(initial_conditions_dir)
    n_process_tag = f"Nprocesses{n_processes}"
    paths = sorted(
        path
        for path in initial_conditions_dir.glob("initial_vertex_states_*.npz")
        if instance_tag in path.name and n_process_tag in path.name
    )

    if len(paths) == 0:
        print("\nInitial condition files actually found:")
        for path in sorted(initial_conditions_dir.glob("initial_vertex_states_*.npz")):
            print(" ", path.name)
        raise FileNotFoundError(
            f"No initial condition file found containing both {instance_tag} "
            f"and {n_process_tag} in {initial_conditions_dir}"
        )

    if len(paths) > 1:
        raise RuntimeError(
            f"More than one initial condition file found for {instance_tag}, "
            f"{n_process_tag}:\n" + "\n".join(str(path) for path in paths)
        )

    return paths[0]


def load_initial_vertex_states(
    initial_conditions_dir: Path,
    instance_tag: str,
    n_processes: int,
) -> tuple[Path, np.ndarray]:
    """Load t=0 vertex states saved by the simulation runner."""

    path = find_initial_conditions_path(
        initial_conditions_dir=initial_conditions_dir,
        instance_tag=instance_tag,
        n_processes=n_processes,
    )

    print()
    print("Using initial-condition file:")
    print(path)

    with np.load(path, allow_pickle=False) as data:
        initial_vertex_states = data["initial_vertex_states"].astype(
            np.int8, copy=False
        )

    print("initial_vertex_states shape =", initial_vertex_states.shape)
    print("initial_vertex_states dtype  =", initial_vertex_states.dtype)

    return path, initial_vertex_states


def x0_all_from_initial_vertex_states(
    initial_vertex_states: np.ndarray,
    N: int,
    v1: np.ndarray,
    v2: np.ndarray,
    deg: np.ndarray,
    deg_f2: np.ndarray,
    deg_f3: np.ndarray,
) -> np.ndarray:
    """Convert many t=0 vertex-state snapshots to x=(S, SI, SS)/N rows."""

    x0_all = np.empty((initial_vertex_states.shape[0], 3), dtype=np.float64)
    for row_idx, states in enumerate(initial_vertex_states):
        x0_all[row_idx], _ = x3_and_susceptible_degree_moments_from_states(
            states=states,
            N=N,
            v1=v1,
            v2=v2,
            deg=deg,
            deg_f2=deg_f2,
            deg_f3=deg_f3,
            S_state=S_state,
            I_state=I_state,
        )

    return x0_all


def empirical_C0_from_x0_all(x0_all: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute empirical C0 for U=sqrt(N)*(X/N-mean[X/N]) from x0 samples."""

    good_x0 = np.all(np.isfinite(x0_all), axis=1)
    x0_all_good = x0_all[good_x0]

    if len(x0_all_good) < 2:
        raise ValueError("At least two initial snapshots are required for empirical C0.")

    phi0_empirical = np.mean(x0_all_good, axis=0)
    xi0_all = np.sqrt(N) * (x0_all_good - phi0_empirical)
    C0 = np.cov(xi0_all, rowvar=False, ddof=1)

    return C0, x0_all_good


RUN_ID = args.run_id
PARAMETER_SUBDIR = args.parameter_subdir
GRAPH_OUTPUT_SUBDIR = args.graph_output_subdir

dynamics = "SIS"

beta = args.beta
gamma = args.gamma

PLOT_T_MAX = args.plot_t_max
SAVE_ANALYSIS_OUTPUT = args.save_analysis_output
SAVE_FIGURES = args.save_figures


# ============================================================
# graph
# ============================================================

lmbd = args.lmbd
kmin = args.kmin
kmax = args.kmax

N = args.N

# ============================================================
# choose graph instance and number of processes
# ============================================================


INSTANCE_NUM = args.instance_num
INSTANCE_TAG = f"instanceNo{INSTANCE_NUM:04d}"

N_processes = args.n_processes

run_dir = resolve_run_dir(RUN_ID)
parameter_dir = resolve_parameter_dir(run_dir, PARAMETER_SUBDIR)
graphs_dir = resolve_unique_analysis_dir(
    parameter_dir=parameter_dir,
    leaf_name="Graphs",
    graph_output_subdir=GRAPH_OUTPUT_SUBDIR,
)
curves_dir = resolve_unique_analysis_dir(
    parameter_dir=parameter_dir,
    leaf_name="Curves",
    graph_output_subdir=GRAPH_OUTPUT_SUBDIR,
)
full_process_dir = parameter_dir / "FullProcess"
initial_conditions_dir = graphs_dir.parent / "InitialConditions"
AME_dir = resolve_ame_dir(
    run_dir=run_dir,
    parameter_dir=parameter_dir,
    graph_name=graphs_dir.parent.name,
)
base_dir = parameter_dir / "Langevin" / graphs_dir.parent.name
simID = run_dir.name

# ============================================================
# model parameters
# ============================================================

S_state = 0
I_state = 1

# This script implements the 3-variable SIS Langevin version:
#     x = (x_S, x_SI, x_SS)
# using the SI infection part plus the SIS recovery addition.
#
# Approximation:
#     no derivatives of muS2, muS3, or muI2 are included in J.

# ============================================================
# time grid / parallel settings
# ============================================================

N_time_points = args.n_time_points
t_min = 0.0

N_WORKERS = args.n_workers

# Numerical guard against division by x_S=0 or x_I=0.
EPS = 1.0e-14

# If True, C(0) is the empirical covariance of
#     U(0) = sqrt(N) * (X(0)/N - mean[X(0)/N])
# from the initial snapshots.
# If False, C(0)=0.
if args.use_empirical_c0 is None:
    C0_SOURCE = args.c0_source
elif args.use_empirical_c0:
    C0_SOURCE = "full-process"
else:
    C0_SOURCE = "analytical"

USE_EMPIRICAL_C0 = C0_SOURCE != "analytical"

# ============================================================
# graph helpers
# ============================================================


def graph_degrees_from_edges(N, v1, v2):
    deg = np.bincount(v1, minlength=N) + np.bincount(v2, minlength=N)
    return deg.astype(np.int64, copy=False)


def x3_and_susceptible_degree_moments_from_states(
    states,
    N,
    v1,
    v2,
    deg,
    deg_f2,  # k(k-1)
    deg_f3,  # k(k-1)(k-2)
    S_state=0,
    I_state=1,
):
    """
    Returns the scaled 3-vector

        x = (x_S, x_SI, x_SS) = (X_S, X_SI, X_SS) / N

    with the convention

        X_S  = number of susceptible vertices,
        X_SI = number of undirected SI edges,
        X_SS = number of susceptible-susceptible half-edges
             = 2 * number of undirected SS edges
             = sum_{i in S} X_{SS,i}.

    Also returns susceptible degree moment sums needed for

        muS_2 = <k(k-1)|S> / <k|S>^2,
        muS_3 = <k(k-1)(k-2)|S> / <k|S>^3.
    """

    S_mask = states == S_state
    I_mask = states == I_state

    X_S = np.count_nonzero(S_mask)

    S1 = S_mask[v1]
    S2 = S_mask[v2]
    I1 = I_mask[v1]
    I2 = I_mask[v2]

    # Undirected SI edge contributes once.
    X_SI = np.count_nonzero((S1 & I2) | (I1 & S2))

    # Oriented SS convention: an undirected SS edge contributes two.
    X_SS = 2 * np.count_nonzero(S1 & S2)

    x = np.array([X_S, X_SI, X_SS], dtype=np.float64) / float(N)

    # Moment sums over susceptible vertices.
    K0 = float(X_S)
    K1 = float(np.sum(deg[S_mask]))
    K2 = float(np.sum(deg_f2[S_mask]))
    K3 = float(np.sum(deg_f3[S_mask]))

    moments = np.array([K0, K1, K2, K3], dtype=np.float64)

    return x, moments


# ============================================================
# multiprocessing globals
# ============================================================

_G_time_grid = None
_G_N = None
_G_v1 = None
_G_v2 = None
_G_deg = None
_G_deg_f2 = None
_G_deg_f3 = None
_G_S_state = None
_G_I_state = None


def init_worker(time_grid, N, v1, v2, deg, deg_f2, deg_f3, S_state, I_state):
    global _G_time_grid
    global _G_N
    global _G_v1
    global _G_v2
    global _G_deg
    global _G_deg_f2
    global _G_deg_f3
    global _G_S_state
    global _G_I_state

    _G_time_grid = time_grid
    _G_N = N
    _G_v1 = v1
    _G_v2 = v2
    _G_deg = deg
    _G_deg_f2 = deg_f2
    _G_deg_f3 = deg_f3
    _G_S_state = S_state
    _G_I_state = I_state


def process_one_full_process_file(full_process_path):
    """
    Loads one full-process file and samples it left-continuously on _G_time_grid.

    Returns
    -------
    x3_t : (n_times, 3)
        Scaled (X_S, X_SI, X_SS)/N for this realization.
    degree_moment_t : (n_times, 4)
        [#S, sum_S k, sum_S k(k-1), sum_S k(k-1)(k-2)] for this realization.
    valid_t : (n_times,)
        True where the time grid has a valid left-continuous state.
    S_count_t : (n_times,)
        Unscaled X_S(t) for this realization. Used for empirical Var(X_S).
    """

    full_process_path = Path(full_process_path)
    n_times = len(_G_time_grid)

    x3_t = np.full((n_times, 3), np.nan, dtype=np.float64)
    degree_moment_t = np.zeros((n_times, 4), dtype=np.float64)
    valid_t = np.zeros(n_times, dtype=bool)
    S_count_t = np.full(n_times, np.nan, dtype=np.float64)

    with np.load(full_process_path, allow_pickle=False) as process_data:
        raw_times = process_data["raw_times"]
        raw_vertex_states = process_data["raw_vertex_states"]

        row_indices = np.searchsorted(raw_times, _G_time_grid, side="right") - 1

        for time_idx, row_idx in enumerate(row_indices):
            if row_idx < 0:
                continue

            states = raw_vertex_states[row_idx]

            x, moments = x3_and_susceptible_degree_moments_from_states(
                states=states,
                N=_G_N,
                v1=_G_v1,
                v2=_G_v2,
                deg=_G_deg,
                deg_f2=_G_deg_f2,
                deg_f3=_G_deg_f3,
                S_state=_G_S_state,
                I_state=_G_I_state,
            )

            x3_t[time_idx] = x
            degree_moment_t[time_idx] = moments
            valid_t[time_idx] = True
            S_count_t[time_idx] = moments[0]

    return x3_t, degree_moment_t, valid_t, S_count_t


# ============================================================
# muS from susceptible degree moments
# ============================================================


def muS_from_degree_moments(degree_moments_t):
    """
    degree_moments_t[t] = [sum 1_{S}, sum_{S} k,
                           sum_{S} k(k-1), sum_{S} k(k-1)(k-2)]
    aggregated over all realizations contributing to time t.
    """

    K0 = degree_moments_t[:, 0]
    K1 = degree_moments_t[:, 1]
    K2 = degree_moments_t[:, 2]
    K3 = degree_moments_t[:, 3]

    mean_k = np.full_like(K0, np.nan, dtype=np.float64)
    mean_f2 = np.full_like(K0, np.nan, dtype=np.float64)
    mean_f3 = np.full_like(K0, np.nan, dtype=np.float64)

    nonzero_S = K0 > 0.0
    mean_k[nonzero_S] = K1[nonzero_S] / K0[nonzero_S]
    mean_f2[nonzero_S] = K2[nonzero_S] / K0[nonzero_S]
    mean_f3[nonzero_S] = K3[nonzero_S] / K0[nonzero_S]

    muS2_t = np.zeros_like(K0, dtype=np.float64)
    muS3_t = np.zeros_like(K0, dtype=np.float64)

    good = np.isfinite(mean_k) & (mean_k > 0.0)
    muS2_t[good] = mean_f2[good] / (mean_k[good] ** 2)
    muS3_t[good] = mean_f3[good] / (mean_k[good] ** 3)

    return muS2_t, muS3_t, mean_k, mean_f2, mean_f3


# ============================================================
# muI from susceptible degree moments by complement
# ============================================================


def muI2_from_susceptible_degree_moments(
    susceptible_degree_moments_t,
    counts_t,
    total_degree_moments,
):
    """
    Computes only muI2 from susceptible degree moments by complement.

    susceptible_degree_moments_t is aggregated over realizations, so
    total_degree_moments must be multiplied by counts_t.
    """

    susceptible_degree_moments_t = np.asarray(
        susceptible_degree_moments_t,
        dtype=np.float64,
    )
    counts_t = np.asarray(counts_t, dtype=np.float64)
    total_degree_moments = np.asarray(total_degree_moments, dtype=np.float64)

    infected_degree_moments_t = (
        counts_t[:, None] * total_degree_moments[None, :] - susceptible_degree_moments_t
    )

    I0 = infected_degree_moments_t[:, 0]
    I1 = infected_degree_moments_t[:, 1]
    I2 = infected_degree_moments_t[:, 2]

    muI2_t = np.zeros_like(I0, dtype=np.float64)

    good = (I0 > 0.0) & (I1 > 0.0)

    # muI2 = <k(k-1)|I> / <k|I>^2
    #       = (I2/I0) / (I1/I0)^2
    #       = I0 * I2 / I1^2
    muI2_t[good] = I0[good] * I2[good] / (I1[good] ** 2)

    return muI2_t


# ============================================================
# SI infection part of Jacobian
# State order: (x_S, x_SI, x_SS)
# No muS derivative included.
# ============================================================


def build_J_SIdynamics_from_x3_sans_muS_derivative(
    x,
    muS2,
    beta=1.0,
    eps=1.0e-14,
):
    """
    SI/infection part of the Jacobian for the 3-variable formalism.

        H_S  = - beta x_SI
        H_SI = beta muS2 x_SI (x_SS - x_SI)/x_S - beta x_SI
        H_SS = -2 beta muS2 x_SI x_SS/x_S

    No derivative of muS2 is included.
    muS3 is accepted for interface consistency but not used in J.
    """

    xS, xSI, xSS = map(float, x)

    J = np.zeros((3, 3), dtype=np.float64)

    if xS <= eps:
        return J

    inv_xS = 1.0 / xS
    inv_xS2 = inv_xS * inv_xS

    J[0, 0] = 0.0
    J[0, 1] = -beta
    J[0, 2] = 0.0

    J[1, 0] = -beta * muS2 * xSI * (xSS - xSI) * inv_xS2
    J[1, 1] = beta * muS2 * (xSS - 2.0 * xSI) * inv_xS - beta
    J[1, 2] = beta * muS2 * xSI * inv_xS

    J[2, 0] = 2.0 * beta * muS2 * xSI * xSS * inv_xS2
    J[2, 1] = -2.0 * beta * muS2 * xSS * inv_xS
    J[2, 2] = -2.0 * beta * muS2 * xSI * inv_xS

    return J


# ============================================================
# SIS recovery addition to J
# State order: (x_S, x_SI, x_SS)
# This is added to the SI/infection Jacobian.
# ============================================================


def build_J_SISaddition_from_x3(gamma=1.0):
    """
    Recovery contribution to the SIS Jacobian.

    H_S  recovery part = gamma * (1 - x_S)
    H_SI recovery part = gamma * (<k> - 3 x_SI - x_SS)
    H_SS recovery part = 2 gamma * x_SI
    """

    J_add = np.zeros((3, 3), dtype=np.float64)

    J_add[0, 0] = -gamma

    J_add[1, 1] = -3.0 * gamma
    J_add[1, 2] = -gamma

    J_add[2, 1] = 2.0 * gamma

    return J_add


def build_J_SIS_from_x3_sans_mu_derivatives(
    x,
    muS2,
    beta=1.0,
    gamma=1.0,
    eps=1.0e-14,
):
    """
    Full 3D SIS Jacobian under the approximation
    d(muS2)/dx = d(muS3)/dx = d(muI2)/dx = 0.
    """

    J_SI = build_J_SIdynamics_from_x3_sans_muS_derivative(
        x=x,
        muS2=muS2,
        beta=beta,
        eps=eps,
    )

    J_add = build_J_SISaddition_from_x3(
        gamma=gamma,
    )

    return J_SI + J_add


# ============================================================
# SI infection part of B
# State order: (x_S, x_SI, x_SS)
# ============================================================


def build_B_SIdynamics_from_x3(
    x,
    muS2,
    muS3,
    beta=1.0,
    eps=1.0e-14,
):
    """
    SI/infection noise covariance B^{S -> I}.
    State order: (x_S, x_SI, x_SS).
    """

    xS, xSI, xSS = map(float, x)

    B = np.zeros((3, 3), dtype=np.float64)

    if xS <= eps:
        return B

    inv_xS = 1.0 / xS
    inv_xS2 = inv_xS * inv_xS

    B[0, 0] = beta * xSI

    B[0, 1] = -beta * (muS2 * xSI * (xSS - xSI) * inv_xS - xSI)
    B[1, 0] = B[0, 1]

    B[0, 2] = 2.0 * beta * muS2 * xSI * xSS * inv_xS
    B[2, 0] = B[0, 2]

    B[1, 1] = beta * (
        muS3 * xSI * (xSS - xSI) ** 2 * inv_xS2
        - muS2 * xSI * (xSS - 3.0 * xSI) * inv_xS
        + xSI
    )

    B[1, 2] = -2.0 * beta * muS3 * xSI * xSS * (xSS - xSI) * inv_xS2
    B[2, 1] = B[1, 2]

    B[2, 2] = 4.0 * beta * xSI * xSS * inv_xS * (muS3 * xSS * inv_xS + muS2)

    B = 0.5 * (B + B.T)

    return B


# ============================================================
# SIS recovery addition to B
# State order: (x_S, x_SI, x_SS)
# This is added to the SI/infection B matrix.
# ============================================================


def build_B_SISaddition_from_x3(
    x,
    muI2,
    gamma=1.0,
    mean_degree=1.0,
    eps=1.0e-14,
):
    """
    Recovery contribution B^{I -> S} to the SIS noise matrix.

    Uses:
        x_II = <k> - x_SS - 2 x_SI
        x_I  = 1 - x_S
    """

    xS, xSI, xSS = map(float, x)

    B_add = np.zeros((3, 3), dtype=np.float64)

    xI = 1.0 - xS

    if xI <= eps:
        # No infected vertices, so no recovery noise.
        return B_add

    inv_xI = 1.0 / xI

    xII = mean_degree - xSS - 2.0 * xSI

    # Optional tiny numerical cleanup.
    if xII < 0.0 and xII > -1.0e-12:
        xII = 0.0

    diff = xII - xSI

    B_add[0, 0] = gamma * xI

    B_add[0, 1] = gamma * diff
    B_add[1, 0] = B_add[0, 1]

    B_add[0, 2] = 2.0 * gamma * xSI
    B_add[2, 0] = B_add[0, 2]

    B_add[1, 1] = gamma * (muI2 * diff * diff * inv_xI + xII + xSI)

    B_add[1, 2] = gamma * (2.0 * muI2 * xSI * diff * inv_xI - 2.0 * xSI)
    B_add[2, 1] = B_add[1, 2]

    B_add[2, 2] = gamma * (4.0 * xSI * (muI2 * xSI * inv_xI + 1.0))

    B_add = 0.5 * (B_add + B_add.T)

    return B_add


def build_B_SIS_from_x3(
    x,
    muS2,
    muS3,
    muI2,
    beta=1.0,
    gamma=1.0,
    mean_degree=1.0,
    eps=1.0e-14,
):
    """
    Full 3D SIS noise covariance matrix:
        B = B^{S -> I} + B^{I -> S}
    """

    B_SI = build_B_SIdynamics_from_x3(
        x=x,
        muS2=muS2,
        muS3=muS3,
        beta=beta,
        eps=eps,
    )

    B_add = build_B_SISaddition_from_x3(
        x=x,
        muI2=muI2,
        gamma=gamma,
        mean_degree=mean_degree,
        eps=eps,
    )

    return B_SI + B_add


# ============================================================
# covariance ODE solver
# ============================================================


def integrate_covariance_equation_solve_ivp(
    time_grid,
    J_t,
    B_t,
    C0=None,
    method="DOP853",
    rtol=1e-7,
    atol=1e-9,
):
    """
    Integrates

        dC/dt = J C + C J.T + B

    using scipy.solve_ivp.
    """

    time_grid = np.asarray(time_grid, dtype=np.float64)
    J_t = np.asarray(J_t, dtype=np.float64)
    B_t = np.asarray(B_t, dtype=np.float64)

    n_times = len(time_grid)
    M = J_t.shape[1]

    if C0 is None:
        C0 = np.zeros((M, M), dtype=np.float64)
    else:
        C0 = np.asarray(C0, dtype=np.float64)

    J_interp = interp1d(
        time_grid,
        J_t,
        axis=0,
        kind="linear",
        fill_value="extrapolate",
        assume_sorted=True,
    )

    B_interp = interp1d(
        time_grid,
        B_t,
        axis=0,
        kind="linear",
        fill_value="extrapolate",
        assume_sorted=True,
    )

    def rhs(t, C_flat):
        C = C_flat.reshape(M, M)

        J = J_interp(t)
        B = B_interp(t)

        C_dot = J @ C + C @ J.T + B

        return C_dot.ravel()

    sol = solve_ivp(
        rhs,
        t_span=(time_grid[0], time_grid[-1]),
        y0=C0.ravel(),
        t_eval=time_grid,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    if not sol.success:
        raise RuntimeError(f"Covariance integration failed: {sol.message}")

    C_t = sol.y.T.reshape(n_times, M, M)

    # Numerical symmetrization.
    C_t = 0.5 * (C_t + np.swapaxes(C_t, 1, 2))

    return C_t


##############################################################
# AME extractions
##############################################################


def extract_from_AME(AME_dir, N, lmbd, kmin, kmax, beta, gamma):
    AME_path, t, s_sol, i_sol, s_states, i_states, k_values, Pk = load_AME_solution(
        AME_dir,
        N,
        lmbd,
        kmin,
        kmax,
        beta,
        gamma,
    )

    t = np.asarray(t, dtype=np.float64)

    s_sol = np.asarray(s_sol, dtype=np.float64)
    i_sol = np.asarray(i_sol, dtype=np.float64)

    s_states = np.asarray(s_states, dtype=int)
    i_states = np.asarray(i_states, dtype=int)

    k_s, m_s = s_states.T
    k_i, m_i = i_states.T

    mbar_s = k_s - m_s
    mbar_i = k_i - m_i

    # If Pk was not saved, reconstruct it.
    if Pk is None or k_values is None:
        from scipy.special import factorial

        k_values = np.arange(kmin, kmax + 1)
        Pk = lmbd**k_values / factorial(k_values) * np.exp(-lmbd)
        Pk = Pk / np.sum(Pk)
    else:
        Pk = np.asarray(Pk, dtype=np.float64)
        k_values = np.asarray(k_values, dtype=int)

    Pk_dict = dict(zip(k_values, Pk))

    P_k_s = np.array([Pk_dict[k] for k in k_s], dtype=np.float64)
    P_k_i = np.array([Pk_dict[k] for k in k_i], dtype=np.float64)

    # ========================================================
    # AME totals
    # ========================================================

    total_s = np.sum(P_k_s[:, None] * s_sol, axis=0)
    total_i = np.sum(P_k_i[:, None] * i_sol, axis=0)

    # Same convention as Langevin x = (x_S, x_SI, x_SS).
    #
    # total_si = undirected SI edges / N
    # total_ss = oriented SS half-edges / N = 2 * SS_edges / N
    total_si = np.sum(P_k_s[:, None] * m_s[:, None] * s_sol, axis=0)
    total_ss = np.sum(P_k_s[:, None] * mbar_s[:, None] * s_sol, axis=0)

    # Optional I-side SI check:
    total_si_from_i_side = np.sum(P_k_i[:, None] * mbar_i[:, None] * i_sol, axis=0)

    # ========================================================
    # susceptible degree moments
    # ========================================================

    S_K0 = total_s
    S_K1 = np.sum(P_k_s[:, None] * k_s[:, None] * s_sol, axis=0)
    S_K2 = np.sum(P_k_s[:, None] * (k_s * (k_s - 1))[:, None] * s_sol, axis=0)
    S_K3 = np.sum(
        P_k_s[:, None] * (k_s * (k_s - 1) * (k_s - 2))[:, None] * s_sol, axis=0
    )

    muS2 = np.zeros_like(t, dtype=np.float64)
    muS3 = np.zeros_like(t, dtype=np.float64)

    good_S = (S_K0 > 0.0) & (S_K1 > 0.0)

    # muS2 = <k(k-1)|S> / <k|S>^2
    #      = (S_K2/S_K0) / (S_K1/S_K0)^2
    #      = S_K0 * S_K2 / S_K1^2
    muS2[good_S] = S_K0[good_S] * S_K2[good_S] / (S_K1[good_S] ** 2)

    # muS3 = <k(k-1)(k-2)|S> / <k|S>^3
    #      = (S_K3/S_K0) / (S_K1/S_K0)^3
    #      = S_K0^2 * S_K3 / S_K1^3
    muS3[good_S] = (S_K0[good_S] ** 2) * S_K3[good_S] / (S_K1[good_S] ** 3)

    # ========================================================
    # infected degree moments, useful for SIS B recovery term
    # ========================================================

    I_K0 = total_i
    I_K1 = np.sum(P_k_i[:, None] * k_i[:, None] * i_sol, axis=0)
    I_K2 = np.sum(P_k_i[:, None] * (k_i * (k_i - 1))[:, None] * i_sol, axis=0)

    muI2 = np.zeros_like(t, dtype=np.float64)

    good_I = (I_K0 > 0.0) & (I_K1 > 0.0)

    muI2[good_I] = I_K0[good_I] * I_K2[good_I] / (I_K1[good_I] ** 2)

    mean_degree = float(np.sum(k_values * Pk))

    print()
    print("AME extraction checks")
    print("---------------------")
    print("max |S + I - 1| =", np.max(np.abs(total_s + total_i - 1.0)))
    print(
        "max |SI from S side - SI from I side| =",
        np.max(np.abs(total_si - total_si_from_i_side)),
    )

    return (t, total_s, total_i, total_si, total_ss, muS2, muS3, muI2, mean_degree)


# ============================================================
# main
# ============================================================


def main():
    start_total = time.time()

    if SAVE_ANALYSIS_OUTPUT or SAVE_FIGURES:
        base_dir.mkdir(parents=True, exist_ok=True)
    else:
        print()
        print("Dry run")
        print("-------")
        print("Analysis output and figure saving are disabled.")

    # ========================================================
    # find and load graph file
    # ========================================================

    graph_path, N, v1, v2 = load_graph_file(
        graphs_dir=graphs_dir,
        instance_tag=INSTANCE_TAG,
    )

    print()
    print("Graph")
    print("-----")
    print("graph_path =", graph_path)
    print("N =", N)
    print("number of undirected edges =", len(v1))

    deg = graph_degrees_from_edges(N=N, v1=v1, v2=v2)
    deg_f2 = deg * (deg - 1)
    deg_f3 = deg * (deg - 1) * (deg - 2)

    mean_degree = float(np.mean(deg))

    print("mean degree =", mean_degree)
    print("min degree  =", int(np.min(deg)))
    print("max degree  =", int(np.max(deg)))

    # ========================================================
    # load and use AME solutions
    # ========================================================

    (
        t,
        x_S_AME,
        x_I_AME,
        x_SI_AME,
        x_SS_AME,
        muS2_AME,
        muS3_AME,
        muI2_AME,
        mean_degree_AME,
    ) = extract_from_AME(AME_dir, N, lmbd, kmin, kmax, beta, gamma)

    AME_S = N * x_S_AME
    AME_I = N * x_I_AME

    x_AME_t = np.column_stack([x_S_AME, x_SI_AME, x_SS_AME])

    print()
    print("AME mean degree =", mean_degree_AME)
    print("Graph mean degree =", mean_degree)

    # ========================================================
    # setting the AME time grid "t" as the simulation driven Langevin time grid "time_grid", too
    # ========================================================

    time_grid = t
    n_time_points_actual = len(time_grid)

    if PLOT_T_MAX is None:
        plot_mask = np.ones_like(time_grid, dtype=bool)
    else:
        plot_mask = time_grid <= PLOT_T_MAX

    print()
    print("Time grid")
    print("---------")
    print(f"t_min = {t[0]}")
    print(f"t_max = {t[-1]}")
    print(f"number of times = {n_time_points_actual}")
    print(f"dt = {time_grid[1] - time_grid[0]}")

    n_times = len(time_grid)

    # ========================================================
    # load projected curve data for empirical Var(S) comparison
    # ========================================================

    curve_path = find_curve_path(
        curves_dir=curves_dir,
        instance_tag=INSTANCE_TAG,
        n_processes=N_processes,
    )
    curve_data = load_curve_data(curve_path)

    curve_time_grid = np.asarray(curve_data["time_grid"], dtype=np.float64)
    curve_mean_XS_fraction = np.asarray(curve_data["mean_fractions"][:, 0], dtype=np.float64)
    curve_var_XS_fraction = np.asarray(curve_data["var_fractions"][:, 0], dtype=np.float64)

    if len(curve_time_grid) == n_times and np.allclose(curve_time_grid, time_grid):
        snapshot_mean_XS_fraction = curve_mean_XS_fraction
        snapshot_var_XS_fraction = curve_var_XS_fraction
    else:
        print()
        print("Interpolating curve summaries onto AME time grid")
        print("-----------------------------------------------")
        print(f"curve times = {len(curve_time_grid)}")
        print(f"AME times   = {n_times}")
        snapshot_mean_XS_fraction = np.interp(
            time_grid, curve_time_grid, curve_mean_XS_fraction
        )
        snapshot_var_XS_fraction = np.interp(
            time_grid, curve_time_grid, curve_var_XS_fraction
        )

    snapshot_mean_XS_count = N * snapshot_mean_XS_fraction
    snapshot_var_XS_count = (N**2) * snapshot_var_XS_fraction

    print()
    print("C0 source")
    print("---------")
    print(C0_SOURCE)

    # ========================================================
    # optional parallel pass through full-process snapshots:
    #   - empirical mean x_t = E[X/N]
    #   - empirical susceptible degree muS
    #   - empirical infected degree muI2 by complement
    #   - empirical snapshot Var(X_S)
    # ========================================================

    counts_t = np.full(n_times, N_processes, dtype=np.int64)
    x0_all_good = np.empty((0, 3), dtype=np.float64)
    phi0_empirical = x_AME_t[0].copy()
    C0 = np.zeros((3, 3), dtype=np.float64)

    if C0_SOURCE == "full-process":
        full_process_paths = find_full_process_paths(
            full_process_dir=full_process_dir,
            instance_tag=INSTANCE_TAG,
            n_processes=N_processes,
        )

        print()
        print("Full-process files")
        print("------------------")
        print("number of files =", len(full_process_paths))

        print()
        print("Computing empirical x_t, muS, muI2, and snapshot Var(X_S) in parallel")
        print("------------------------------------------------------------------------")
        print(f"N_WORKERS = {N_WORKERS}")

        start_snapshots = time.time()

        n_files = len(full_process_paths)
        x3_sum_t = np.zeros((n_times, 3), dtype=np.float64)
        counts_t = np.zeros(n_times, dtype=np.int64)
        degree_moment_sum_t = np.zeros((n_times, 4), dtype=np.float64)
        x0_all = np.full((n_files, 3), np.nan, dtype=np.float64)

        chunksize = max(1, n_files // (4 * N_WORKERS))

        with ProcessPoolExecutor(
            max_workers=N_WORKERS,
            initializer=init_worker,
            initargs=(
                time_grid,
                N,
                v1,
                v2,
                deg,
                deg_f2,
                deg_f3,
                S_state,
                I_state,
            ),
        ) as executor:

            iterator = executor.map(
                process_one_full_process_file,
                full_process_paths,
                chunksize=chunksize,
            )

            for file_idx, (
                x3_t_one,
                degree_moment_t_one,
                valid_t_one,
                S_count_t_one,
            ) in enumerate(iterator):
                valid_rows = valid_t_one

                x3_sum_t[valid_rows] += x3_t_one[valid_rows]
                counts_t[valid_rows] += 1
                degree_moment_sum_t[valid_rows] += degree_moment_t_one[valid_rows]

                if valid_t_one[0]:
                    x0_all[file_idx] = x3_t_one[0]

                if (file_idx + 1) % 50 == 0 or (file_idx + 1) == n_files:
                    print(f"processed {file_idx + 1}/{n_files} files")

        valid_times = counts_t > 0
        if not np.all(valid_times):
            print()
            print("WARNING")
            print("-------")
            print("Some time points had zero contributing processes.")
            print("They will remain NaN in x_t.")

        x_t = np.full((n_times, 3), np.nan, dtype=np.float64)
        x_t[valid_times] = x3_sum_t[valid_times] / counts_t[valid_times, None]

        (
            muS2_t,
            muS3_t,
            mean_k_given_S_t,
            mean_f2_given_S_t,
            mean_f3_given_S_t,
        ) = muS_from_degree_moments(degree_moment_sum_t)

        total_degree_moments = np.array(
            [
                float(N),
                float(np.sum(deg)),
                float(np.sum(deg_f2)),
                float(np.sum(deg_f3)),
            ],
            dtype=np.float64,
        )

        muI2_t = muI2_from_susceptible_degree_moments(
            susceptible_degree_moments_t=degree_moment_sum_t,
            counts_t=counts_t,
            total_degree_moments=total_degree_moments,
        )

        C0, x0_all_good = empirical_C0_from_x0_all(x0_all, N)
        phi0_empirical = np.mean(x0_all_good, axis=0)

        # Force first empirical mean to be exactly consistent with the C0 sample.
        x_t[0] = phi0_empirical

        print()
        print("Snapshot pass finished")
        print("----------------------")
        print("x_t shape:", x_t.shape)
        print(f"min contributing processes per time = {counts_t.min()}")
        print(f"max contributing processes per time = {counts_t.max()}")
        print(f"time = {time.time() - start_snapshots:.3f} seconds")

    else:
        n_files = N_processes
        x_t = x_AME_t.copy()
        muS2_t = muS2_AME.copy()
        muS3_t = muS3_AME.copy()
        muI2_t = muI2_AME.copy()
        mean_k_given_S_t = np.full(n_times, np.nan, dtype=np.float64)
        mean_f2_given_S_t = np.full(n_times, np.nan, dtype=np.float64)
        mean_f3_given_S_t = np.full(n_times, np.nan, dtype=np.float64)

        print()
        print("Skipping full-process trajectory loading.")
        print("Using AME trajectory and AME degree moments for Langevin coefficients.")

        if C0_SOURCE == "initial-conditions":
            _, initial_vertex_states = load_initial_vertex_states(
                initial_conditions_dir=initial_conditions_dir,
                instance_tag=INSTANCE_TAG,
                n_processes=N_processes,
            )
            x0_all = x0_all_from_initial_vertex_states(
                initial_vertex_states=initial_vertex_states,
                N=N,
                v1=v1,
                v2=v2,
                deg=deg,
                deg_f2=deg_f2,
                deg_f3=deg_f3,
            )
            C0, x0_all_good = empirical_C0_from_x0_all(x0_all, N)
            phi0_empirical = np.mean(x0_all_good, axis=0)
        elif C0_SOURCE == "analytical":
            x0_all_good = np.empty((0, 3), dtype=np.float64)
        else:
            raise ValueError(f"Unknown C0_SOURCE={C0_SOURCE!r}")

    var_XS0_from_C0 = N * C0[0, 0]
    if len(x0_all_good) >= 2:
        var_XS0_from_snapshots = np.var(N * x0_all_good[:, 0], ddof=1)
    else:
        var_XS0_from_snapshots = np.nan

    print()
    print("Initial Var(X_S) sanity check")
    print("-----------------------------")
    print(f"Var(X_S(0)) from C0        = {var_XS0_from_C0}")
    print(f"Var(X_S(0)) from C0 source = {var_XS0_from_snapshots}")
    if np.isfinite(var_XS0_from_snapshots) and var_XS0_from_snapshots != 0.0:
        print(
            f"ratio                      = {var_XS0_from_C0 / var_XS0_from_snapshots}"
        )

    # ========================================================
    # compute J_SIS(t), B_SIS(t)
    # ========================================================

    print()
    print("Computing 3x3 J_SIS_t and B_SIS_t")
    print("----------------------------------")

    start_JB = time.time()

    J_SIS_t = np.zeros((n_times, 3, 3), dtype=np.float64)
    B_SIS_t = np.zeros((n_times, 3, 3), dtype=np.float64)

    for time_idx in range(n_times):
        if not np.all(np.isfinite(x_t[time_idx])):
            continue

        J_SIS_t[time_idx] = build_J_SIS_from_x3_sans_mu_derivatives(
            x=x_t[time_idx],
            muS2=muS2_t[time_idx],
            beta=beta,
            gamma=gamma,
            eps=EPS,
        )

        B_SIS_t[time_idx] = build_B_SIS_from_x3(
            x=x_t[time_idx],
            muS2=muS2_t[time_idx],
            muS3=muS3_t[time_idx],
            muI2=muI2_t[time_idx],
            beta=beta,
            gamma=gamma,
            mean_degree=mean_degree,
            eps=EPS,
        )

        if (time_idx + 1) % 50 == 0 or time_idx + 1 == n_times:
            print(f"computed J_SIS and B_SIS for {time_idx + 1}/{n_times} times")

    print()
    print("J_SIS_t and B_SIS_t finished")
    print("----------------------------")
    print("J_SIS_t shape:", J_SIS_t.shape)
    print("B_SIS_t shape:", B_SIS_t.shape)
    print(f"time = {time.time() - start_JB:.3f} seconds")

    # ========================================================
    # integrate covariance equation
    # ========================================================

    print()
    print("Integrating 3D SIS Langevin covariance C_t")
    print("------------------------------------------")

    start_C = time.time()

    C_t = integrate_covariance_equation_solve_ivp(
        time_grid=time_grid,
        J_t=J_SIS_t,
        B_t=B_SIS_t,
        C0=C0,
    )

    print()
    print("C_t finished")
    print("------------")
    print("C_t shape:", C_t.shape)
    print(f"time = {time.time() - start_C:.3f} seconds")

    # ========================================================
    # compute AME-driven J_SIS(t), B_SIS(t)
    # ========================================================

    print()
    print("Computing AME-driven 3x3 J_SIS_t and B_SIS_t")
    print("---------------------------------------------")

    start_JB_AME = time.time()

    J_SIS_AME_t = np.zeros((n_times, 3, 3), dtype=np.float64)
    B_SIS_AME_t = np.zeros((n_times, 3, 3), dtype=np.float64)

    for time_idx in range(n_times):
        if not np.all(np.isfinite(x_AME_t[time_idx])):
            continue

        J_SIS_AME_t[time_idx] = build_J_SIS_from_x3_sans_mu_derivatives(
            x=x_AME_t[time_idx],
            muS2=muS2_AME[time_idx],
            beta=beta,
            gamma=gamma,
            eps=EPS,
        )

        B_SIS_AME_t[time_idx] = build_B_SIS_from_x3(
            x=x_AME_t[time_idx],
            muS2=muS2_AME[time_idx],
            muS3=muS3_AME[time_idx],
            muI2=muI2_AME[time_idx],
            beta=beta,
            gamma=gamma,
            mean_degree=mean_degree_AME,
            eps=EPS,
        )

        if (time_idx + 1) % 50 == 0 or time_idx + 1 == n_times:
            print(
                f"computed AME-driven J_SIS and B_SIS for {time_idx + 1}/{n_times} times"
            )

    print()
    print("AME-driven J_SIS_t and B_SIS_t finished")
    print("---------------------------------------")
    print("J_SIS_AME_t shape:", J_SIS_AME_t.shape)
    print("B_SIS_AME_t shape:", B_SIS_AME_t.shape)
    print(f"time = {time.time() - start_JB_AME:.3f} seconds")

    # ========================================================
    # integrate AME-driven covariance equation
    # ========================================================

    print()
    print("Integrating AME-driven 3D SIS Langevin covariance C_AME_t")
    print("--------------------------------------------------------")

    start_C_AME = time.time()

    C_AME_t = integrate_covariance_equation_solve_ivp(
        time_grid=time_grid,
        J_t=J_SIS_AME_t,
        B_t=B_SIS_AME_t,
        C0=C0,
    )

    print()
    print("C_AME_t finished")
    print("----------------")
    print("C_AME_t shape:", C_AME_t.shape)
    print(f"time = {time.time() - start_C_AME:.3f} seconds")

    # ========================================================
    # Langevin Var(X_S) and empirical comparison
    # ========================================================

    # U = sqrt(N) * (X/N - x), so X = N x + sqrt(N) U.
    # Therefore Var(X_S count)    ~= N * Var(U_S) = N * C_SS,
    # and       Var(X_S fraction) ~= Var(U_S) / N = C_SS / N.

    mean_XS_fraction = x_t[:, 0]
    mean_XSI_fraction = x_t[:, 1]
    mean_XSS_fraction = x_t[:, 2]

    mean_XS_count = N * mean_XS_fraction
    mean_XSI_count = N * mean_XSI_fraction
    mean_XSS_count = N * mean_XSS_fraction

    mean_XI_count = N - mean_XS_count

    var_XS_U = C_t[:, 0, 0]
    var_XS_count_langevin = N * var_XS_U
    var_XS_fraction_langevin = var_XS_U / N

    var_XS_U_AMEdriven = C_AME_t[:, 0, 0]
    var_XS_count_langevin_AMEdriven = N * var_XS_U_AMEdriven
    var_XS_fraction_langevin_AMEdriven = var_XS_U_AMEdriven / N

    var_XS_count_abs_error = var_XS_count_langevin - snapshot_var_XS_count
    var_XS_fraction_abs_error = var_XS_fraction_langevin - snapshot_var_XS_fraction

    var_XS_count_abs_error = var_XS_count_langevin - snapshot_var_XS_count
    var_XS_fraction_abs_error = var_XS_fraction_langevin - snapshot_var_XS_fraction

    var_XS_count_rel_error = np.full(n_times, np.nan, dtype=np.float64)
    var_XS_fraction_rel_error = np.full(n_times, np.nan, dtype=np.float64)

    var_XS_count_rel_error_AMEdriven = np.full(n_times, np.nan, dtype=np.float64)
    var_XS_fraction_rel_error_AMEdriven = np.full(n_times, np.nan, dtype=np.float64)

    var_XS_count_abs_error_AMEdriven = (
        var_XS_count_langevin_AMEdriven - snapshot_var_XS_count
    )

    var_XS_fraction_abs_error_AMEdriven = (
        var_XS_fraction_langevin_AMEdriven - snapshot_var_XS_fraction
    )

    nonzero_count = snapshot_var_XS_count != 0.0
    nonzero_fraction = snapshot_var_XS_fraction != 0.0

    var_XS_count_rel_error[nonzero_count] = (
        var_XS_count_abs_error[nonzero_count] / snapshot_var_XS_count[nonzero_count]
    )

    var_XS_fraction_rel_error[nonzero_fraction] = (
        var_XS_fraction_abs_error[nonzero_fraction]
        / snapshot_var_XS_fraction[nonzero_fraction]
    )

    var_XS_count_rel_error_AMEdriven[nonzero_count] = (
        var_XS_count_abs_error_AMEdriven[nonzero_count]
        / snapshot_var_XS_count[nonzero_count]
    )

    var_XS_fraction_rel_error_AMEdriven[nonzero_fraction] = (
        var_XS_fraction_abs_error_AMEdriven[nonzero_fraction]
        / snapshot_var_XS_fraction[nonzero_fraction]
    )

    print()
    print("Var(X_S) comparison")
    print("-------------------")
    print("At initial time:")
    print(f"t_initial                      = {time_grid[0]}")
    print(f"SIS Langevin Var(X_S count)    = {var_XS_count_langevin[0]}")
    print(f"Snapshot Var(X_S count)        = {snapshot_var_XS_count[0]}")
    if snapshot_var_XS_count[0] != 0.0:
        print(
            f"ratio                          = {var_XS_count_langevin[0] / snapshot_var_XS_count[0]}"
        )

    print()
    print("At final time:")
    print(f"t_final                        = {time_grid[-1]}")
    print(f"SIS Langevin Var(X_S count)    = {var_XS_count_langevin[-1]}")
    print(f"Snapshot Var(X_S count)        = {snapshot_var_XS_count[-1]}")
    print(f"Absolute error                 = {var_XS_count_abs_error[-1]}")
    print(f"Relative error                 = {var_XS_count_rel_error[-1]}")
    print()
    print(f"SIS Langevin Var(X_S fraction) = {var_XS_fraction_langevin[-1]}")
    print(f"Snapshot Var(X_S fraction)     = {snapshot_var_XS_fraction[-1]}")
    print(f"Absolute error fraction        = {var_XS_fraction_abs_error[-1]}")
    print(f"Relative error fraction        = {var_XS_fraction_rel_error[-1]}")

    # ========================================================
    # plot S and I
    # ========================================================

    fig, ax = plt.subplots()

    ax.plot(
        time_grid[plot_mask],
        mean_XS_count[plot_mask],
        label="S, sim",
    )

    ax.plot(
        time_grid[plot_mask],
        mean_XI_count[plot_mask],
        label="I, sim",
    )

    ax.plot(
        t[plot_mask],
        AME_S[plot_mask],
        ls="--",
        label="S, AME",
    )

    ax.plot(
        time_grid[plot_mask],
        AME_I[plot_mask],
        ls="--",
        label="I, AME",
    )

    ax.set_xlabel("t")
    ax.set_ylabel("count")
    ax.legend()

    SI_plot_path = (
        base_dir / f"mean_S_I_SIS_{INSTANCE_TAG}_Ntime{n_time_points_actual}.png"
    )
    if SAVE_FIGURES:
        fig.savefig(SI_plot_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    if SAVE_FIGURES:
        print()
        print("Saved S/I plot")
        print("--------------")
        print(SI_plot_path)

    # ========================================================
    # plot simulation-only variance
    # ========================================================

    fig, ax = plt.subplots()

    ax.plot(
        time_grid[plot_mask],
        snapshot_var_XS_count[plot_mask],
        label="Simulation Var(S)",
    )

    ax.set_xlabel("t")
    ax.set_ylabel("variance, count scale")
    ax.legend()

    sim_var_plot_path = (
        base_dir
        / f"simulation_only_VarS_SIS_{INSTANCE_TAG}_Ntime{n_time_points_actual}.png"
    )
    if SAVE_FIGURES:
        fig.savefig(sim_var_plot_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    if SAVE_FIGURES:
        print()
        print("Saved simulation-only variance plot")
        print("-----------------------------------")
        print(sim_var_plot_path)

    # ========================================================
    # plot Langevin vs simulation variance
    # ========================================================

    plot_metadata_1 = (
        rf"$N={N}$, "
        rf"$N_{{processes}}={N_processes}$, "
        rf"$\beta={beta}$, "
        rf"$\gamma={gamma}$, "
        rf"$k_{{\min}}={kmin}$, "
        rf"$k_{{\max}}={kmax}$, "
        rf"$\lambda={lmbd:.3g}$, "
    )

    plot_metadata_2 = rf"dynamics = {dynamics}, " rf"simID = {simID}"

    fig, ax = plt.subplots()

    ax.plot(
        time_grid[plot_mask],
        var_XS_count_langevin[plot_mask],
        label="3D SIS Langevin Var(X_S), sim-driven",
    )

    ax.plot(
        time_grid[plot_mask],
        var_XS_count_langevin_AMEdriven[plot_mask],
        label="3D SIS Langevin Var(X_S), AME-driven",
    )

    ax.plot(
        time_grid[plot_mask],
        snapshot_var_XS_count[plot_mask],
        "--",
        label="Snapshot Var(X_S)",
    )

    ax.set_title(
        f"Langevin vs simulation variance\n{plot_metadata_1}\n{plot_metadata_2}"
    )
    ax.set_xlabel("t")
    ax.set_ylabel("Var(X_S count)")
    ax.legend()

    plot_path = (
        base_dir
        / f"compare_3D_SIS_VarXS_{INSTANCE_TAG}_Ntime{n_time_points_actual}.png"
    )
    if SAVE_FIGURES:
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # ========================================================
    # plot relative error
    # ========================================================

    fig, ax = plt.subplots()

    ax.plot(
        time_grid[plot_mask],
        var_XS_count_rel_error[plot_mask],
        label="Relative error of sim-driven",
    )

    ax.plot(
        time_grid[plot_mask],
        var_XS_count_rel_error_AMEdriven[plot_mask],
        label="Relative error of AME-driven",
    )

    ax.axhline(0.0, linewidth=0.8)

    ax.set_xlabel("t")
    ax.set_ylabel("relative error in Var(X_S count)")
    ax.legend()

    rel_error_plot_path = (
        base_dir
        / f"compare_3D_SIS_VarXS_rel_error_{INSTANCE_TAG}_Ntime{n_time_points_actual}.png"
    )
    if SAVE_FIGURES:
        fig.savefig(rel_error_plot_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    plot_metadata = (
        rf"$\beta={beta}$, "
        rf"$\gamma={gamma}$, "
        rf"$N={N}$, "
        rf"$N_{{runs}}={n_files}$"
    )

    # ========================================================
    # relative change of muS2, muS3, and muI2
    # ========================================================

    muS2_relative_change = np.full_like(muS2_t, np.nan, dtype=np.float64)
    muS3_relative_change = np.full_like(muS3_t, np.nan, dtype=np.float64)
    muI2_relative_change = np.full_like(muI2_t, np.nan, dtype=np.float64)

    if muS2_t[0] != 0.0:
        muS2_relative_change = (muS2_t - muS2_t[0]) / muS2_t[0]

    if muS3_t[0] != 0.0:
        muS3_relative_change = (muS3_t - muS3_t[0]) / muS3_t[0]

    if muI2_t[0] != 0.0:
        muI2_relative_change = (muI2_t - muI2_t[0]) / muI2_t[0]

    # ========================================================
    # plot relative change of muS2, muS3, and muI2
    # ========================================================

    fig, ax = plt.subplots()

    ax.plot(
        time_grid[plot_mask],
        muS2_relative_change[plot_mask],
        label=r"$(\mu^S_2(t)-\mu^S_2(0))/\mu^S_2(0)$",
    )

    ax.plot(
        time_grid[plot_mask],
        muS3_relative_change[plot_mask],
        label=r"$(\mu^S_3(t)-\mu^S_3(0))/\mu^S_3(0)$",
    )

    ax.plot(
        time_grid[plot_mask],
        muI2_relative_change[plot_mask],
        label=r"$(\mu^I_2(t)-\mu^I_2(0))/\mu^I_2(0)$",
    )

    ax.axhline(0.0, linewidth=0.8)

    ax.set_title(f"Relative change of degree moments\n{plot_metadata}")
    ax.set_xlabel("t")
    ax.set_ylabel("relative change")
    ax.legend()

    mu_plot_path = (
        base_dir
        / f"relative_change_muS2_muS3_muI2_{INSTANCE_TAG}_Ntime{n_time_points_actual}.png"
    )
    if SAVE_FIGURES:
        fig.savefig(mu_plot_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # ========================================================
    # save
    # ========================================================

    out_path = (
        base_dir
        / f"langevin_3D_SIS_VarXS_{INSTANCE_TAG}_Ntime{n_time_points_actual}.npz"
    )

    if SAVE_ANALYSIS_OUTPUT:
        np.savez_compressed(
            out_path,
            time_grid=time_grid,
            n_time_points=n_time_points_actual,
            x_t=x_t,
            J_SIS_t=J_SIS_t,
            B_SIS_t=B_SIS_t,
            C_t=C_t,
            C0=C0,
            counts_t=counts_t,
            muS2_t=muS2_t,
            muS3_t=muS3_t,
            muI2_t=muI2_t,
            mean_k_given_S_t=mean_k_given_S_t,
            mean_f2_given_S_t=mean_f2_given_S_t,
            mean_f3_given_S_t=mean_f3_given_S_t,
            mean_XS_fraction=mean_XS_fraction,
            mean_XS_count=mean_XS_count,
            mean_XSI_fraction=mean_XSI_fraction,
            mean_XSI_count=mean_XSI_count,
            mean_XSS_fraction=mean_XSS_fraction,
            mean_XSS_count=mean_XSS_count,
            var_XS_U=var_XS_U,
            var_XS_count_langevin=var_XS_count_langevin,
            var_XS_fraction_langevin=var_XS_fraction_langevin,
            snapshot_mean_XS_count=snapshot_mean_XS_count,
            snapshot_var_XS_count=snapshot_var_XS_count,
            snapshot_mean_XS_fraction=snapshot_mean_XS_fraction,
            snapshot_var_XS_fraction=snapshot_var_XS_fraction,
            var_XS_count_abs_error=var_XS_count_abs_error,
            var_XS_count_rel_error=var_XS_count_rel_error,
            var_XS_fraction_abs_error=var_XS_fraction_abs_error,
            var_XS_fraction_rel_error=var_XS_fraction_rel_error,
            muS2_relative_change=muS2_relative_change,
            muS3_relative_change=muS3_relative_change,
            muI2_relative_change=muI2_relative_change,
            phi0_empirical=phi0_empirical,
            x0_all=x0_all_good,
            beta=beta,
            gamma=gamma,
            S_state=S_state,
            I_state=I_state,
            N=N,
            deg=deg,
            deg_f2=deg_f2,
            deg_f3=deg_f3,
            mean_degree=mean_degree,
            x_AME_t=x_AME_t,
            AME_S=AME_S,
            AME_I=AME_I,
            x_S_AME=x_S_AME,
            x_I_AME=x_I_AME,
            x_SI_AME=x_SI_AME,
            x_SS_AME=x_SS_AME,
            muS2_AME=muS2_AME,
            muS3_AME=muS3_AME,
            muI2_AME=muI2_AME,
            mean_degree_AME=mean_degree_AME,
            J_SIS_AME_t=J_SIS_AME_t,
            B_SIS_AME_t=B_SIS_AME_t,
            C_AME_t=C_AME_t,
            var_XS_U_AMEdriven=var_XS_U_AMEdriven,
            var_XS_count_langevin_AMEdriven=var_XS_count_langevin_AMEdriven,
            var_XS_fraction_langevin_AMEdriven=var_XS_fraction_langevin_AMEdriven,
            var_XS_count_abs_error_AMEdriven=var_XS_count_abs_error_AMEdriven,
            var_XS_count_rel_error_AMEdriven=var_XS_count_rel_error_AMEdriven,
            var_XS_fraction_abs_error_AMEdriven=var_XS_fraction_abs_error_AMEdriven,
            var_XS_fraction_rel_error_AMEdriven=var_XS_fraction_rel_error_AMEdriven,
        )

        print()
        print("Saved analysis output")
        print("---------------------")
        print(out_path)
    else:
        print()
        print("Skipped analysis output")
        print("-----------------------")
        print(out_path)

    print()
    print("Useful arrays")
    print("-------------")
    print("time_grid")
    print("x_t")
    print("J_SIS_t")
    print("B_SIS_t")
    print("C_t")
    print("muS2_t")
    print("muS3_t")
    print("muI2_t")
    print("mean_XS_count")
    print("var_XS_count_langevin")
    print("snapshot_var_XS_count")
    print("var_XS_count_abs_error")
    print("var_XS_count_rel_error")

    print()
    print("Total time")
    print("----------")
    print(f"{time.time() - start_total:.3f} seconds")

    return (
        time_grid,
        x_t,
        J_SIS_t,
        B_SIS_t,
        C_t,
        muS2_t,
        muS3_t,
        muI2_t,
        mean_XS_count,
        var_XS_count_langevin,
        snapshot_var_XS_count,
        var_XS_count_abs_error,
        var_XS_count_rel_error,
    )


if __name__ == "__main__":
    (
        time_grid,
        x_t,
        J_SIS_t,
        B_SIS_t,
        C_t,
        muS2_t,
        muS3_t,
        muI2_t,
        mean_XS_count,
        var_XS_count_langevin,
        snapshot_var_XS_count,
        var_XS_count_abs_error,
        var_XS_count_rel_error,
    ) = main()
