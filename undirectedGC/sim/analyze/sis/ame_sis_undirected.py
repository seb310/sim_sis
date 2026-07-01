import argparse
from pathlib import Path

import numpy as np
from scipy.special import factorial, comb
from scipy.integrate import solve_ivp

#################################################################################################
################# MODEL COMES INTO PLAY ONLY IN THE DEFINITION OF RATES F AND R #################
#################################################################################################

model = "SIS"

graph_type = "Poisson"
FLOAT_BITS = 64
MAKE_DIAGNOSTIC_PLOTS = False
TIME_GRID_KIND = "uniform"
EARLY_T_MAX = 10.0
EARLY_T_POINTS = 500
LATE_T_POINTS = 150
GRAPH_MODEL = "poisson"
REGULAR_DEGREE = 5
POWER_LAW_EXPONENT = 2.5
POWER_LAW_KMIN = 3
POWER_LAW_KMAX = 20
RUN_ID = "SISsimUNDIRECTED2026_06_23_082728"
PARAMETER_SUBDIR = "beta_1p0_gamma_1p0"
GRAPH_OUTPUT_SUBDIR = "N1000_k10"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def make_ame_time_grid(
    t_end: float,
    num_t_points: int,
    *,
    kind: str = "uniform",
    early_t_max: float = EARLY_T_MAX,
    early_t_points: int = EARLY_T_POINTS,
    late_t_points: int = LATE_T_POINTS,
    dtype=np.float64,
) -> np.ndarray:
    if kind == "uniform":
        return np.linspace(0.0, t_end, num_t_points, dtype=dtype)

    if kind != "early-dense":
        raise ValueError("time grid kind must be either 'uniform' or 'early-dense'")

    if t_end <= 0.0:
        raise ValueError("t_end must be positive")
    if early_t_max <= 0.0:
        raise ValueError("early_t_max must be positive")
    if early_t_points < 2:
        raise ValueError("early_t_points must be >= 2")
    if late_t_points < 2:
        raise ValueError("late_t_points must be >= 2")

    early_t_max = min(float(early_t_max), float(t_end))
    if early_t_max == t_end:
        return np.linspace(0.0, t_end, early_t_points, dtype=dtype)

    t_early = np.linspace(0.0, early_t_max, early_t_points, endpoint=False)
    t_late = np.linspace(early_t_max, t_end, late_t_points)
    return np.concatenate([t_early, t_late]).astype(dtype, copy=False)


def make_degree_distribution(
    graph_model: str,
    *,
    lmbd: float,
    k_min: int,
    k_max: int,
    regular_degree: int,
    power_law_exponent: float,
    power_law_kmin: int,
    power_law_kmax: int,
    dtype,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if graph_model == "poisson":
        kv = np.arange(k_min, k_max + 1)
        Pk = lmbd**kv / factorial(kv) * np.exp(-lmbd)
        Pk /= Pk.sum()
        return kv, Pk.astype(dtype), k_min, k_max

    if graph_model == "k_regular":
        if regular_degree < 0:
            raise ValueError("regular_degree must be non-negative")
        kv = np.array([regular_degree], dtype=int)
        Pk = np.array([1.0], dtype=dtype)
        return kv, Pk, regular_degree, regular_degree

    if graph_model == "power_law":
        if power_law_exponent <= 0:
            raise ValueError("power_law_exponent must be positive")
        if power_law_kmin < 0:
            raise ValueError("power_law_kmin must be non-negative")
        if power_law_kmax < power_law_kmin:
            raise ValueError("power_law_kmax must be >= power_law_kmin")

        kv = np.arange(power_law_kmin, power_law_kmax + 1)
        Pk = kv.astype(dtype) ** (-power_law_exponent)
        Pk /= Pk.sum()
        return kv, Pk.astype(dtype), power_law_kmin, power_law_kmax

    raise ValueError(f"Unknown graph_model={graph_model!r}")


def filename_float_token(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def make_output_filename(
    *,
    graph_model: str,
    N: int,
    lmbd: float,
    k_min: int,
    k_max: int,
    regular_degree: int,
    power_law_exponent: float,
    beta: float,
    gamma: float,
) -> str:
    beta_token = filename_float_token(beta)
    gamma_token = filename_float_token(gamma)

    if graph_model == "poisson":
        lmbd_token = filename_float_token(lmbd)
        graph_token = f"poisson_lmbd{lmbd_token}_kmin{k_min}_kmax{k_max}"
    elif graph_model == "k_regular":
        graph_token = f"k_regular_k{regular_degree}"
    elif graph_model == "power_law":
        exponent_token = filename_float_token(power_law_exponent)
        graph_token = f"power_law_exp{exponent_token}_kmin{k_min}_kmax{k_max}"
    else:
        raise ValueError(f"Unknown graph_model={graph_model!r}")

    return f"ode_solution_{graph_token}_N{N}_beta{beta_token}_gamma{gamma_token}.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve deterministic AME ODEs for SIS on undirected random graphs."
    )
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--parameter-subdir", default=PARAMETER_SUBDIR)
    parser.add_argument("--graph-output-subdir", default=GRAPH_OUTPUT_SUBDIR)

    parser.add_argument(
        "--graph-model",
        choices=("poisson", "k_regular", "power_law"),
        default=GRAPH_MODEL,
    )
    parser.add_argument("--regular-degree", type=int, default=REGULAR_DEGREE)
    parser.add_argument("--power-law-exponent", type=float, default=POWER_LAW_EXPONENT)
    parser.add_argument("--power-law-kmin", type=int, default=POWER_LAW_KMIN)
    parser.add_argument("--power-law-kmax", type=int, default=POWER_LAW_KMAX)
    parser.add_argument("--N", type=int, default=defaults["N"])
    parser.add_argument(
        "--lmbd",
        "--lambda",
        dest="lmbd",
        type=float,
        default=defaults["lambda"],
    )
    parser.add_argument("--kmin", type=int, default=defaults["k_min"])
    parser.add_argument("--kmax", type=int, default=defaults["k_max"])
    parser.add_argument("--beta", type=float, default=defaults["beta"])
    parser.add_argument("--gamma", type=float, default=defaults["gamma (0 for SI)"])
    parser.add_argument("--rho0", type=float, default=defaults["rho0inGC"])
    parser.add_argument("--t-end", type=float, default=defaults["t_end"])
    parser.add_argument("--num-t-points", type=int, default=defaults["num_t_points"])
    parser.add_argument(
        "--time-grid-kind",
        choices=("uniform", "early-dense"),
        default=TIME_GRID_KIND,
    )
    parser.add_argument("--early-t-max", type=float, default=EARLY_T_MAX)
    parser.add_argument("--early-t-points", type=int, default=EARLY_T_POINTS)
    parser.add_argument("--late-t-points", type=int, default=LATE_T_POINTS)
    parser.add_argument("--float-bits", type=int, choices=(32, 64), default=FLOAT_BITS)

    return parser.parse_args()

# ---------------- Default parameters ----------------
defaults = {
    "N": 1000,
    "lambda": 10,
    "k_min": 3,
    "k_max": 20,
    "beta": 1.0,
    "gamma (0 for SI)": 1.0,
    "rho0inGC": 0.05,
    "t_end": 50.0,
    "num_t_points": 300,
}

args = parse_args()

RUN_ID = args.run_id
PARAMETER_SUBDIR = args.parameter_subdir
GRAPH_OUTPUT_SUBDIR = args.graph_output_subdir

params = {
    "graph_model": args.graph_model,
    "N": args.N,
    "lambda": args.lmbd,
    "k_min": args.kmin,
    "k_max": args.kmax,
    "regular_degree": args.regular_degree,
    "power_law_exponent": args.power_law_exponent,
    "power_law_kmin": args.power_law_kmin,
    "power_law_kmax": args.power_law_kmax,
    "beta": args.beta,
    "gamma (0 for SI)": args.gamma,
    "rho0inGC": args.rho0,
    "t_end": args.t_end,
    "num_t_points": args.num_t_points,
}

print("Using parameters:")
for k, v in params.items():
    print(f"{k} = {v}")
print(f"run_id = {RUN_ID}")
print(f"parameter_subdir = {PARAMETER_SUBDIR}")
print(f"graph_output_subdir = {GRAPH_OUTPUT_SUBDIR}")
print(f"time_grid_kind = {args.time_grid_kind}")
if args.time_grid_kind == "early-dense":
    print(f"early_t_max = {args.early_t_max}")
    print(f"early_t_points = {args.early_t_points}")
    print(f"late_t_points = {args.late_t_points}")

N = params["N"]
graph_model = params["graph_model"]
lmbd = params["lambda"]
k_min = params["k_min"]
k_max = params["k_max"]
regular_degree = params["regular_degree"]
power_law_exponent = params["power_law_exponent"]
power_law_kmin = params["power_law_kmin"]
power_law_kmax = params["power_law_kmax"]
beta = params["beta"]
gamma = params["gamma (0 for SI)"]
rho0 = params["rho0inGC"]
t_end = params["t_end"]
num_t_points = params["num_t_points"]

# ---------------- Float precision ----------------

float_bits = args.float_bits

float_dtype = np.float32 if float_bits == 32 else np.float64
print(f"Using {float_bits}-bit floats.\n")

# ---------------- Degree distribution ----------------
kv, Pk, k_min, k_max = make_degree_distribution(
    graph_model,
    lmbd=lmbd,
    k_min=k_min,
    k_max=k_max,
    regular_degree=regular_degree,
    power_law_exponent=power_law_exponent,
    power_law_kmin=power_law_kmin,
    power_law_kmax=power_law_kmax,
    dtype=float_dtype,
)


mk = np.sum(kv * Pk)

print("mk=", mk)

print("Expected degree =", mk)

z = Pk[0]

# ---------------- STATES ----------------
Nm = k_max + 1

# --- S: (k,m) resolved ---
s_states = []
for k in range(k_min, k_max + 1):
    for m in range(k + 1):
        s_states.append((k, m))

# --- I: (k,m) resolved ---
i_states = []
for k in range(k_min, k_max + 1):
    for m in range(k + 1):
        i_states.append((k, m))

s_states = np.array(s_states, dtype=int)
i_states = np.array(i_states, dtype=int)

Ns = len(s_states)
Ni = len(i_states)

# ---------------- Coordinates ----------------
k_s, m_s = s_states.T
k_i, m_i = i_states.T

# ---------------- Precompute ----------------
mbar_s = (k_s - m_s).astype(float_dtype)
mbar_i = (k_i - m_i).astype(float_dtype)

#######################################################
################# MODEL COMES IN HERE #################
#######################################################
F = (beta * m_s).astype(float_dtype)
R = gamma * np.ones_like(m_i, dtype=float_dtype)
#######################################################
#######################################################

Pk_dict = dict(zip(kv, Pk))
P_k_s = np.array([Pk_dict[k] for k in k_s], dtype=float_dtype)
P_k_i = np.array([Pk_dict[k] for k in k_i], dtype=float_dtype)

weighted_mbar_s = P_k_s * mbar_s
weighted_m_s = P_k_s * m_s

weighted_mbar_i = P_k_i * mbar_i
weighted_m_i = P_k_i * m_i


# ---------------- Lookup ----------------
s_lookup = {(k, m): i for i, (k, m) in enumerate(s_states)}
i_lookup = {(k, m): i for i, (k, m) in enumerate(i_states)}

# ---------------- Neighbor indices ----------------
idx_s_mm1 = np.full(Ns, -1, dtype=int)
for idx, (k, m) in enumerate(s_states):
    if m > 0:
        idx_s_mm1[idx] = s_lookup.get((k, m - 1), -1)

idx_i_mm1 = np.full(Ni, -1, dtype=int)
for idx, (k, m) in enumerate(i_states):
    if m > 0:
        idx_i_mm1[idx] = i_lookup.get((k, m - 1), -1)

valid_s_mm1 = idx_s_mm1 >= 0
valid_i_mm1 = idx_i_mm1 >= 0

idx_s_mp1 = np.full(Ns, -1, dtype=int)
for idx, (k, m) in enumerate(s_states):
    if m < k:
        idx_s_mp1[idx] = s_lookup.get((k, m + 1), -1)

idx_i_mp1 = np.full(Ni, -1, dtype=int)
for idx, (k, m) in enumerate(i_states):
    if m < k:
        idx_i_mp1[idx] = i_lookup.get((k, m + 1), -1)

valid_s_mp1 = idx_s_mp1 >= 0
valid_i_mp1 = idx_i_mp1 >= 0

# ---------------- S -> I mapping ----------------
idx_s_to_i = np.array([i_lookup[(k, m)] for k, m in s_states])


# ---------------- Initial conditions ----------------
s = np.zeros(Ns, dtype=float_dtype)
i = np.zeros(Ni, dtype=float_dtype)


s = (1 - rho0) * comb(k_s, m_s) * rho0**m_s * (1 - rho0) ** (mbar_s)


i = rho0 * comb(k_i, m_i) * rho0**m_i * (1 - rho0) ** (mbar_i)

# ---------------- checking initial conditions --------------------

s_total_init = np.sum(P_k_s * s)
i_total_init = np.sum(P_k_i * i)

total_init = s_total_init + i_total_init

print("Total sum check of initial conditions:")
print("Sum_k,m P(k) s_km =", s_total_init)
print("Sum_k,m,c P(k) i_kmc =", i_total_init)
print("Total =", total_init)

# ---------------- per-degree normalization check of init ----------------

max_dev = -1.0
max_k = None

for k in kv:
    s_sum_k = np.sum(s[k_s == k])
    i_sum_k = np.sum(i[k_i == k])

    total_k = s_sum_k + i_sum_k
    dev_k = abs(total_k - 1.0)

    if dev_k > max_dev:
        max_dev = dev_k
        max_k = k

print("\nPer-k check of initial conditions:")
print("Maximum deviation =", max_dev)
print("Occurs at k =", max_k)

# ---------------- SI two-way check ----------------
mk = np.sum(kv * Pk)
E_per_N = mk / 2.0

si_per_s = np.sum(P_k_s * m_s * s) / E_per_N
si_per_i = np.sum(P_k_i * mbar_i * i) / E_per_N

si_diff = si_per_s - si_per_i

print("\nSI two-way check of initial conditions:")
print("Sum P(k) * m * s_km =", si_per_s)
print("Sum P(k) * (k-m) * i_kmc =", si_per_i)
print("Difference =", si_diff)

# ---------------- edge decomposition check ----------------

mk = np.sum(kv * Pk)  # <k>

# IMPORTANT: these are stub-based quantities → normalize by <k>, not <k>/2
norm = mk

# SS: S-S stubs
SS = np.sum(P_k_s * mbar_s * s) / norm

# SI: S-I stubs from S side
SI = np.sum(P_k_s * m_s * s) / norm

# II: I-I stubs
II = np.sum(P_k_i * m_i * i) / norm

total = SS + 2 * SI + II

print("\nEdge/stub decomposition check (normalized):")
print("SS =", SS)
print("SI =", SI)
print("II =", II)
print("(SS + 2*SI + II)/<k> =", total)
print("Deviation from 1 =", total - 1.0)

# ---------------- 3-point decomposition check ----------------

tri = np.sum(kv * (kv - 1) / 2 * Pk)  # <k>

# IMPORTANT: these are stub-based quantities → normalize by <k>, not <k>/2
norm_3 = tri

SSS = np.sum(P_k_s * s * mbar_s * (mbar_s - 1) / 2) / norm_3
SSI = np.sum(P_k_s * s * mbar_s * m_s) / norm_3
ISI = np.sum(P_k_s * s * m_s * (m_s - 1) / 2) / norm_3

SIS = np.sum(P_k_i * i * mbar_i * (mbar_i - 1) / 2) / norm_3
SII = np.sum(P_k_i * i * mbar_i * m_i) / norm_3
III = np.sum(P_k_i * i * m_i * (m_i - 1) / 2) / norm_3

print("\n3-point decomposition check (normalized):")

print("SSS =", SSS)
print("SSI =", SSI)
print("ISI =", ISI)
print("SIS =", SIS)
print("SII =", SII)
print("III =", III)

total_3 = SSS + SSI + ISI + SIS + SII + III

print("\nSum of all triplet contributions =", total_3)
print("Deviation from 1 =", total_3 - 1.0)


# ---------------- ODE ----------------
def dX_dt(t, X):
    s_vec = X[:Ns]
    i_vec = X[Ns : Ns + Ni]

    denom_beta_s = np.sum(weighted_mbar_s * s_vec)
    denom_beta_i = np.sum(weighted_m_s * s_vec)

    beta_s = (
        np.sum(weighted_mbar_s * s_vec * F) / denom_beta_s if denom_beta_s > 0 else 0.0
    )
    beta_i = (
        np.sum(weighted_m_s * s_vec * F) / denom_beta_i if denom_beta_i > 0 else 0.0
    )

    denom_gamma_s = np.sum(weighted_mbar_i * i_vec)
    denom_gamma_i = np.sum(weighted_m_i * i_vec)

    gamma_s = (
        np.sum(weighted_mbar_i * i_vec * R) / denom_gamma_s
        if denom_gamma_s > 0
        else 0.0
    )
    gamma_i = (
        np.sum(weighted_m_i * i_vec * R) / denom_gamma_i if denom_gamma_i > 0 else 0.0
    )

    # --- S ---
    sdot = np.zeros_like(s_vec)
    sdot = -s_vec * F + i_vec * R - s_vec * (mbar_s * beta_s + m_s * gamma_s)
    sdot[valid_s_mm1] += (
        beta_s * (mbar_s[valid_s_mm1] + 1) * s_vec[idx_s_mm1[valid_s_mm1]]
    )
    sdot[valid_s_mp1] += (
        gamma_s * (m_s[valid_s_mp1] + 1) * s_vec[idx_s_mp1[valid_s_mp1]]
    )

    # --- I ---
    idot = np.zeros_like(i_vec)
    idot = -i_vec * R + s_vec * F - i_vec * (mbar_i * beta_i + m_i * gamma_i)
    idot[valid_i_mm1] += (
        beta_i * (mbar_i[valid_i_mm1] + 1) * i_vec[idx_i_mm1[valid_i_mm1]]
    )
    idot[valid_i_mp1] += (
        gamma_i * (m_i[valid_i_mp1] + 1) * i_vec[idx_i_mp1[valid_i_mp1]]
    )

    return np.concatenate([sdot, idot])


# ---------------- Solve ----------------
X0 = np.concatenate([s, i])
t_eval = make_ame_time_grid(
    t_end=t_end,
    num_t_points=num_t_points,
    kind=args.time_grid_kind,
    early_t_max=args.early_t_max,
    early_t_points=args.early_t_points,
    late_t_points=args.late_t_points,
    dtype=float_dtype,
)

print()
print("AME time grid")
print("-------------")
print(f"kind = {args.time_grid_kind}")
print(f"number of time points = {len(t_eval)}")
print(f"t_min = {t_eval[0]}")
print(f"t_max = {t_eval[-1]}")

sol = solve_ivp(dX_dt, (0, t_end), X0, t_eval=t_eval)
if not sol.success:
    raise RuntimeError(f"AME ODE integration failed: {sol.message}")

# ---------------- Extract ----------------
offset = Ns + Ni
s_sol = sol.y[:Ns]
i_sol = sol.y[Ns:offset]

total_s_t = np.sum(s_sol * P_k_s[:, None], axis=0)
total_i_t = np.sum(i_sol * P_k_i[:, None], axis=0)

# ---------------- Plot S & I ----------------
if MAKE_DIAGNOSTIC_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(t_eval, N * total_s_t, "b--")
    ax.plot(t_eval, N * total_i_t, "r-")
    ax.set_title(f"{model} model")
    plt.close(fig)

# ---------------- Plot S_{k,m} ----------------

if MAKE_DIAGNOSTIC_PLOTS:
    times_to_plot = [0.0, 5.0, 10.0]

    km_list = [(k, m) for (k, m) in s_states]
    km_to_idx = {km: i for i, km in enumerate(km_list)}

    x = np.arange(len(km_list))
    labels = [f"{k},{m}" for (k, m) in km_list]

    fig, ax = plt.subplots(figsize=(14, 6))

    for t_target in times_to_plot:

        idx = np.argmin(np.abs(sol.t - t_target))
        t_real = sol.t[idx]

        s_vec = s_sol[:, idx]

        # ----------------------------
        # WEIGHTING APPLIED HERE
        # ----------------------------
        y = np.array([P_k_s[km_to_idx[km]] * s_vec[km_to_idx[km]] for km in km_list])

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=f"t={t_real:.2f}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=8)

    ax.set_xlabel("(k,m)")
    ax.set_ylabel(r"$P(k)\, s_{k,m}$")

    ax.set_title(r"Weighted $s_{k,m}$ comparison at selected times")

    ax.legend()
    fig.tight_layout()
    plt.close(fig)


# =========================================================
# SAVE ODE OUTPUT (CLEAN FORMAT FOR LATER COMPARISON)
# =========================================================

output_dir = (
    repo_root()
    / "simulation_outputs"
    / "00_sim_SIS"
    / RUN_ID
    / PARAMETER_SUBDIR
    / "AME"
    / GRAPH_OUTPUT_SUBDIR
)
output_dir.mkdir(parents=True, exist_ok=True)

file_npz = output_dir / make_output_filename(
    graph_model=graph_model,
    N=N,
    lmbd=lmbd,
    k_min=k_min,
    k_max=k_max,
    regular_degree=regular_degree,
    power_law_exponent=power_law_exponent,
    beta=beta,
    gamma=gamma,
)

np.savez(
    file_npz,
    # time
    t=sol.t,
    # full state trajectories
    s_sol=s_sol,
    i_sol=i_sol,
    # structure info (IMPORTANT for matching Skm plots)
    s_states=s_states,
    i_states=i_states,
    k_values=kv,
    Pk=Pk,
    N=N,
    model=model,
    graph_type=graph_type,
    graph_model=graph_model,
    lmbd=lmbd,
    k_min=k_min,
    k_max=k_max,
    mean_degree=mk,
    regular_degree=regular_degree,
    power_law_exponent=power_law_exponent,
    power_law_kmin=power_law_kmin,
    power_law_kmax=power_law_kmax,
    beta=beta,
    gamma=gamma,
    rho0=rho0,
    time_grid_kind=args.time_grid_kind,
    early_t_max=args.early_t_max,
    early_t_points=args.early_t_points,
    late_t_points=args.late_t_points,
)

print("\nODE output saved to:")
print(file_npz)
