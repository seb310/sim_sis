import numpy as np
from pathlib import Path
from scipy.special import factorial, comb
from scipy.integrate import solve_ivp

from avg_over_instances_calculator import aggregate_over_instances
from avg_over_instances_calculator_avec_ikm import aggregate_over_instances_avec_ikm

############################
############################
############################
###### LOAD AND SOLVE ######
############################
############################
############################


# =========================================================
# PARAMETERS
# =========================================================

sim_ID_1 = "SIsimUNDIRECTED20260520162403"
sim_ID_2 = "SIsimUNDIRECTED20260525165927"

Nv = "1000"
k_label = "5"

t_window_min = 0.0
t_window_max = 10.0

curves_dir_1 = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID_1}/N{Nv}_k{k_label}/Curves"
)

curves_dir_2 = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID_2}/N{Nv}_k{k_label}/Curves"
)


# =========================================================
# LOAD SIMULATION AGGREGATES
# =========================================================

res_1 = aggregate_over_instances(
    curves_dir=curves_dir_1,
    filename_tag=sim_ID_1,
    tolerance_LCC=0.03
)

res_2 = aggregate_over_instances_avec_ikm(
    curves_dir=curves_dir_2,
    filename_tag=sim_ID_2,
    tolerance_LCC=0.03
)


# =========================================================
# HELPER: EXTRACT SIMULATION DATA
# =========================================================

def masked_or_none(res, key, mask):
    if key not in res:
        return None
    if res[key] is None:
        return None
    return res[key][mask]


def extract_simulation_data(res, t_min, t_max):
    t_full = res["time_grid"]
    mask = (t_full >= t_min) & (t_full <= t_max)

    t = t_full[mask]

    mean_f = res["mean_fractions"][mask]

    s = mean_f[:, 0]
    i = mean_f[:, 1]

    var_f_total = res["var_fractions"][mask]
    var_f_intra = res["var_fractions_intra"][mask]
    var_f_inter = res["var_fractions_inter"][mask]

    var_s_total = var_f_total[:, 0]
    var_i_total = var_f_total[:, 1]

    var_s_intra = var_f_intra[:, 0]
    var_i_intra = var_f_intra[:, 1]

    var_s_inter = var_f_inter[:, 0]
    var_i_inter = var_f_inter[:, 1]

    skm = res["mean_skm"][mask]

    var_skm_total = res["var_skm"][mask]
    var_skm_intra = res["var_skm_intra"][mask]
    var_skm_inter = res["var_skm_inter"][mask]

    ikm = masked_or_none(res, "mean_ikm", mask)

    var_ikm_total = masked_or_none(res, "var_ikm", mask)
    var_ikm_intra = masked_or_none(res, "var_ikm_intra", mask)
    var_ikm_inter = masked_or_none(res, "var_ikm_inter", mask)

    return {
        "t": t,

        "s": s,
        "i": i,

        "mean_fractions": mean_f,

        "var_f_total": var_f_total,
        "var_f_intra": var_f_intra,
        "var_f_inter": var_f_inter,

        "var_s_total": var_s_total,
        "var_i_total": var_i_total,

        "var_s_intra": var_s_intra,
        "var_i_intra": var_i_intra,

        "var_s_inter": var_s_inter,
        "var_i_inter": var_i_inter,

        "skm": skm,

        "var_skm_total": var_skm_total,
        "var_skm_intra": var_skm_intra,
        "var_skm_inter": var_skm_inter,

        "ikm": ikm,

        "var_ikm_total": var_ikm_total,
        "var_ikm_intra": var_ikm_intra,
        "var_ikm_inter": var_ikm_inter,
    }


# =========================================================
# EXTRACT SIM 1 AND SIM 2
# =========================================================

sim_1 = extract_simulation_data(
    res=res_1,
    t_min=t_window_min,
    t_max=t_window_max
)

sim_2 = extract_simulation_data(
    res=res_2,
    t_min=t_window_min,
    t_max=t_window_max
)


# ---------------------------------------------------------
# Optional direct variable aliases: SIM 1
# ---------------------------------------------------------

t_sim_1 = sim_1["t"]

s_1 = sim_1["s"]
i_1 = sim_1["i"]

var_s_total_1 = sim_1["var_s_total"]
var_i_total_1 = sim_1["var_i_total"]

var_s_intra_1 = sim_1["var_s_intra"]
var_i_intra_1 = sim_1["var_i_intra"]

var_s_inter_1 = sim_1["var_s_inter"]
var_i_inter_1 = sim_1["var_i_inter"]

skm_1 = sim_1["skm"]

var_skm_total_1 = sim_1["var_skm_total"]
var_skm_intra_1 = sim_1["var_skm_intra"]
var_skm_inter_1 = sim_1["var_skm_inter"]

ikm_1 = sim_1["ikm"]

var_ikm_total_1 = sim_1["var_ikm_total"]
var_ikm_intra_1 = sim_1["var_ikm_intra"]
var_ikm_inter_1 = sim_1["var_ikm_inter"]


# ---------------------------------------------------------
# Optional direct variable aliases: SIM 2
# ---------------------------------------------------------

t_sim_2 = sim_2["t"]

s_2 = sim_2["s"]
i_2 = sim_2["i"]

var_s_total_2 = sim_2["var_s_total"]
var_i_total_2 = sim_2["var_i_total"]

var_s_intra_2 = sim_2["var_s_intra"]
var_i_intra_2 = sim_2["var_i_intra"]

var_s_inter_2 = sim_2["var_s_inter"]
var_i_inter_2 = sim_2["var_i_inter"]

skm_2 = sim_2["skm"]

var_skm_total_2 = sim_2["var_skm_total"]
var_skm_intra_2 = sim_2["var_skm_intra"]
var_skm_inter_2 = sim_2["var_skm_inter"]

ikm_2 = sim_2["ikm"]

var_ikm_total_2 = sim_2["var_ikm_total"]
var_ikm_intra_2 = sim_2["var_ikm_intra"]
var_ikm_inter_2 = sim_2["var_ikm_inter"]


# =========================================================
# NUMERICS PARAMETERS
# =========================================================

N = 1000
Ek = 5
k_min = 3
k_max = 20
lmbd = 1.0
rho0 = 0.01
t_end = 10.0
num_t_points = 300

float_dtype = np.float64


# =========================================================
# DEGREE DISTRIBUTION
# =========================================================

kv = np.arange(k_min, k_max + 1)

Pk = Ek**kv / factorial(kv) * np.exp(-Ek)
Pk = Pk / Pk.sum()
Pk = Pk.astype(float_dtype)

mk = np.sum(kv * Pk)

mask_kv_geq_1_i = kv >= 1

w_i = (
    np.sum(
        Pk[mask_kv_geq_1_i]
        * kv[mask_kv_geq_1_i]
        * (kv[mask_kv_geq_1_i] - 1)
    )
    / mk
)


# =========================================================
# STATES
# =========================================================

s_states = []
for kk in range(k_min, k_max + 1):
    for mm in range(kk + 1):
        s_states.append((kk, mm))

i_states = []
for kk in range(k_min, k_max + 1):
    for mm in range(kk + 1):
        i_states.append((kk, mm))

s_states = np.array(s_states, dtype=int)
i_states = np.array(i_states, dtype=int)

Ns = len(s_states)
Ni = len(i_states)

k_s, m_s = s_states.T
k_i, m_i = i_states.T


# =========================================================
# PRECOMPUTE
# =========================================================

kmm_s = (k_s - m_s).astype(float_dtype)
kmm_i = (k_i - m_i).astype(float_dtype)

F = (lmbd * m_s).astype(float_dtype)

Pk_dict = dict(zip(kv, Pk))

P_k_s = np.array([Pk_dict[kk] for kk in k_s], dtype=float_dtype)
P_k_i = np.array([Pk_dict[kk] for kk in k_i], dtype=float_dtype)

weighted_kmm_s = P_k_s * kmm_s


# =========================================================
# LOOKUPS AND INDICES
# =========================================================

s_lookup = {
    (kk, mm): idx
    for idx, (kk, mm) in enumerate(s_states)
}

i_lookup = {
    (kk, mm): idx
    for idx, (kk, mm) in enumerate(i_states)
}

idx_s_mm1 = np.full(Ns, -1, dtype=int)
for idx, (kk, mm) in enumerate(s_states):
    if mm > 0:
        idx_s_mm1[idx] = s_lookup.get((kk, mm - 1), -1)

idx_i_mm1 = np.full(Ni, -1, dtype=int)
for idx, (kk, mm) in enumerate(i_states):
    if mm > 0:
        idx_i_mm1[idx] = i_lookup.get((kk, mm - 1), -1)

idx_s_to_i = np.array(
    [i_lookup[(kk, mm)] for kk, mm in s_states],
    dtype=int
)

valid_s_mm1 = idx_s_mm1 >= 0
valid_i_mm1 = idx_i_mm1 >= 0


# =========================================================
# INITIAL CONDITIONS
# =========================================================

s0 = (
    (1.0 - rho0)
    * comb(k_s, m_s)
    * rho0**m_s
    * (1.0 - rho0)**kmm_s
).astype(float_dtype)

i0 = (
    rho0
    * comb(k_i, m_i)
    * rho0**m_i
    * (1.0 - rho0)**kmm_i
).astype(float_dtype)


# =========================================================
# ODE SYSTEM
# =========================================================

def dX_dt(t_current, X):
    s_vec = X[:Ns]
    i_vec = X[Ns:Ns + Ni]

    denom_s = np.sum(weighted_kmm_s * s_vec)
    denom_i = np.sum(P_k_s * m_s * s_vec)

    if denom_s > 0:
        beta_s = np.sum(weighted_kmm_s * s_vec * F) / denom_s
    else:
        beta_s = 0.0

    if denom_i > 0:
        beta_i = np.sum(P_k_s * m_s * s_vec * F) / denom_i
    else:
        beta_i = 0.0

    # -------------------------
    # S equation
    # -------------------------
    sdot = np.zeros_like(s_vec)

    sdot -= s_vec * F
    sdot -= s_vec * (kmm_s * beta_s)

    sdot[valid_s_mm1] += (
        beta_s
        * (kmm_s[valid_s_mm1] + 1.0)
        * s_vec[idx_s_mm1[valid_s_mm1]]
    )

    # -------------------------
    # I equation
    # -------------------------
    idot = np.zeros_like(i_vec)

    np.add.at(
        idot,
        idx_s_to_i,
        F * s_vec
    )

    idot -= i_vec * (kmm_i * beta_i)

    idot[valid_i_mm1] += (
        beta_i
        * (kmm_i[valid_i_mm1] + 1.0)
        * i_vec[idx_i_mm1[valid_i_mm1]]
    )

    # -------------------------
    # Variance equation for S
    # -------------------------
    total_i = np.sum(P_k_i * i_vec)

    mask_m_geq_2_s = m_s >= 2
    mask_k_geq_2_s = k_s >= 2
    mask_k_geq_2_i = k_i >= 2

    first_sum = np.sum(
        P_k_s[mask_m_geq_2_s]
        * N
        * m_s[mask_m_geq_2_s]
        * (m_s[mask_m_geq_2_s] - 1)
        * s_vec[mask_m_geq_2_s]
    )

    second_sum = np.sum(
        -2.0
        * P_k_s[mask_k_geq_2_s]
        * N
        * m_s[mask_k_geq_2_s]
        * s_vec[mask_k_geq_2_s]
        * w_i
        * total_i
    )

    third_sum = np.sum(
        P_k_s
        * N
        * m_s
        * s_vec
    )

    fourth_sum = np.sum(
        2.0
        * N
        * P_k_i
        * m_i
        * i_vec
        * kmm_i
    )

    fifth_sum = (
        -2.0
        * N
        * np.sum(
            P_k_i[mask_k_geq_2_i]
            * kmm_i[mask_k_geq_2_i]
            * (k_i[mask_k_geq_2_i] - 1)
            * i_vec[mask_k_geq_2_i]
        )
        * total_i
    )

    var_s_dot = (
        np.sum(P_k_s * F * s_vec)
        - 2.0 * np.sum(P_k_s * F * s_vec * (1.0 - s_vec)) / N
    )

    var_s_dot_old = (
        first_sum
        + second_sum
        + third_sum
        + fourth_sum
        + fifth_sum
    )

    return np.concatenate(
        [
            sdot,
            idot,
            np.array([var_s_dot, var_s_dot_old], dtype=float_dtype)
        ]
    )


# =========================================================
# SOLVE NUMERICS
# =========================================================

X0 = np.concatenate(
    [
        s0,
        i0,
        np.array([0.0, 0.0], dtype=float_dtype)
    ]
)

t_eval = np.linspace(
    0.0,
    t_end,
    num_t_points,
    dtype=float_dtype
)

sol = solve_ivp(
    dX_dt,
    (0.0, t_end),
    X0,
    t_eval=t_eval
)


# =========================================================
# EXTRACT NUMERICS
# =========================================================

offset = Ns + Ni

t_num = sol.t

s_sol = sol.y[:Ns]
i_sol = sol.y[Ns:offset]

var_s_num = sol.y[offset] / N
var_s_num_old = sol.y[offset + 1] / N

s_num = np.sum(P_k_s[:, None] * s_sol, axis=0)
i_num = np.sum(P_k_i[:, None] * i_sol, axis=0)

var_i_num = var_s_num.copy()


# =========================================================
# NUMERICAL S_km AND I_km ON FRACTION SCALE
# =========================================================

Kmax_s_num = int(np.max(k_s)) + 1
Mmax_s_num = int(np.max(m_s)) + 1

skm_num = np.zeros(
    (len(t_num), Kmax_s_num, Mmax_s_num),
    dtype=float_dtype
)

for a, (kk, mm) in enumerate(s_states):
    skm_num[:, kk, mm] = P_k_s[a] * s_sol[a, :]


Kmax_i_num = int(np.max(k_i)) + 1
Mmax_i_num = int(np.max(m_i)) + 1

ikm_num = np.zeros(
    (len(t_num), Kmax_i_num, Mmax_i_num),
    dtype=float_dtype
)

for a, (kk, mm) in enumerate(i_states):
    ikm_num[:, kk, mm] = P_k_i[a] * i_sol[a, :]


# =========================================================
# COLLECT NUMERICS
# =========================================================

num = {
    "t": t_num,

    "s": s_num,
    "i": i_num,

    "var_s": var_s_num,
    "var_i": var_i_num,
    "var_s_old": var_s_num_old,

    "skm": skm_num,
    "ikm": ikm_num,

    "s_sol_raw": s_sol,
    "i_sol_raw": i_sol,

    "s_states": s_states,
    "i_states": i_states,

    "P_k_s": P_k_s,
    "P_k_i": P_k_i,
    "Pk": Pk,
    "kv": kv,
}

##############################
##############################
##############################
# PLOT MEAN AND VAR TO CHECK #
##############################
##############################
##############################

import matplotlib.pyplot as plt

# =========================================================
# TOTAL VARIANCE PLOT: SIM 1 vs SIM 2 vs NUM
# =========================================================

plt.figure(figsize=(9, 5))

# -------------------------
# S variances
# -------------------------
plt.plot(
    t_sim_1,
    var_s_total_1,
    linestyle="-",
    linewidth=2,
    label="Var(S) SIM 1"
)

plt.plot(
    t_sim_2,
    var_s_total_2,
    linestyle="-.",
    linewidth=2,
    label="Var(S) SIM 2"
)



# -------------------------
# I variances
# -------------------------
plt.plot(
    t_sim_1,
    var_i_total_1,
    linestyle="-",
    linewidth=2,
    label="Var(I) SIM 1"
)

plt.plot(
    t_sim_2,
    var_i_total_2,
    linestyle="-.",
    linewidth=2,
    label="Var(I) SIM 2"
)



plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("Total variance: SIM 1 vs SIM 2 vs NUM")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# =========================================================
# OPTIONAL: MEAN ± STD BANDS FOR S AND I
# =========================================================

std_s_total_1 = np.sqrt(np.maximum(var_s_total_1, 0.0))
std_i_total_1 = np.sqrt(np.maximum(var_i_total_1, 0.0))

std_s_total_2 = np.sqrt(np.maximum(var_s_total_2, 0.0))
std_i_total_2 = np.sqrt(np.maximum(var_i_total_2, 0.0))


plt.figure(figsize=(9, 5))

# -------------------------
# S mean ± std
# -------------------------
plt.plot(
    t_sim_1,
    s_1,
    linestyle="-",
    linewidth=2,
    label="S SIM 1"
)

plt.fill_between(
    t_sim_1,
    s_1 - std_s_total_1,
    s_1 + std_s_total_1,
    alpha=0.15
)

plt.plot(
    t_sim_2,
    s_2,
    linestyle="-.",
    linewidth=2,
    label="S SIM 2"
)

plt.fill_between(
    t_sim_2,
    s_2 - std_s_total_2,
    s_2 + std_s_total_2,
    alpha=0.15
)

plt.plot(
    t_num,
    s_num,
    linestyle="--",
    linewidth=2,
    label="S NUM"
)



# -------------------------
# I mean ± std
# -------------------------
plt.plot(
    t_sim_1,
    i_1,
    linestyle="-",
    linewidth=2,
    label="I SIM 1"
)

plt.fill_between(
    t_sim_1,
    i_1 - std_i_total_1,
    i_1 + std_i_total_1,
    alpha=0.15
)

plt.plot(
    t_sim_2,
    i_2,
    linestyle="-.",
    linewidth=2,
    label="I SIM 2"
)

plt.fill_between(
    t_sim_2,
    i_2 - std_i_total_2,
    i_2 + std_i_total_2,
    alpha=0.15
)

plt.plot(
    t_num,
    i_num,
    linestyle="--",
    linewidth=2,
    label="I NUM"
)


plt.xlabel("Time")
plt.ylabel("Mean fraction")
plt.title("Mean ± total std: SIM 1 vs SIM 2 vs NUM")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()