# SIMULATIONS

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from avg_over_instances_calculator import aggregate_over_instances
from avg_over_instances_calculator_avec_ikm import aggregate_over_instances_avec_ikm

# =========================================================
# PARAMETERS
# =========================================================
sim_ID_1 = "SIsimUNDIRECTED20260520162403"
sim_ID_2 = "SIsimUNDIRECTED20260525165927"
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
# =========================================================
# LOAD AGGREGATED DATA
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
# UNPACK
# =========================================================
t = res_1["time_grid"]

# fractions
mean_f_1 = res_1["mean_fractions"]

var_f_total_1 = res_1["var_fractions"]
var_f_intra_1 = res_1["var_fractions_intra"]
var_f_inter_1 = res_1["var_fractions_inter"]

std_f_total_1 = np.sqrt(var_f_total_1)
std_f_intra_1 = np.sqrt(var_f_intra_1)
std_f_inter_1 = np.sqrt(var_f_inter_1)

# skm
mean_skm_1 = res_1["mean_skm"]

var_skm_total_1 = res_1["var_skm"]
var_skm_intra_1 = res_1["var_skm_intra"]
var_skm_inter_1 = res_1["var_skm_inter"]

std_skm_total_1 = np.sqrt(var_skm_total_1)

############################

mean_f_2 = res_2["mean_fractions"]

var_f_total_2 = res_2["var_fractions"]
var_f_intra_2 = res_2["var_fractions_intra"]
var_f_inter_2 = res_2["var_fractions_inter"]

std_f_total_2 = np.sqrt(var_f_total_2)
std_f_intra_2 = np.sqrt(var_f_intra_2)
std_f_inter_2 = np.sqrt(var_f_inter_2)

# skm
mean_skm_2 = res_2["mean_skm"]

var_skm_total_2 = res_2["var_skm"]
var_skm_intra_2 = res_2["var_skm_intra"]
var_skm_inter_2 = res_2["var_skm_inter"]

std_skm_total_2 = np.sqrt(var_skm_total_2)

mean_ikm_2 = res_2["mean_ikm"]

var_ikm_total_2 = res_2["var_ikm"]
var_ikm_intra_2 = res_2["var_ikm_intra"]
var_ikm_inter_2 = res_2["var_ikm_inter"]

std_ikm_total_2 = np.sqrt(var_ikm_total_2)

# =========================================================
# TIME WINDOW
# =========================================================
t1 = 0.0
t2 = 10.0

mask = (t >= t1) & (t <= t2)

t = t[mask]

mean_f_1 = mean_f_1[mask]

var_f_total_1 = var_f_total_1[mask]
var_f_intra_1 = var_f_intra_1[mask]
var_f_inter_1 = var_f_inter_1[mask]

std_f_total_1 = std_f_total_1[mask]
std_f_intra_1 = std_f_intra_1[mask]
std_f_inter_1 = std_f_inter_1[mask]

mean_skm_1 = mean_skm_1[mask]

var_skm_total_1 = var_skm_total_1[mask]
var_skm_intra_1 = var_skm_intra_1[mask]
var_skm_inter_1 = var_skm_inter_1[mask]

std_skm_total_1 = std_skm_total_1[mask]

#########################################

mean_f_2 = mean_f_2[mask]

var_f_total_2 = var_f_total_2[mask]
var_f_intra_2 = var_f_intra_2[mask]
var_f_inter_2 = var_f_inter_2[mask]

std_f_total_2 = std_f_total_2[mask]
std_f_intra_2 = std_f_intra_2[mask]
std_f_inter_2 = std_f_inter_2[mask]

mean_skm_2 = mean_skm_2[mask]

var_skm_total_2 = var_skm_total_2[mask]
var_skm_intra_2 = var_skm_intra_2[mask]
var_skm_inter_2 = var_skm_inter_2[mask]

std_skm_total_2 = std_skm_total_2[mask]

mean_ikm_2 = mean_ikm_2[mask]

# =========================================================
# BASIC CHECKS
# =========================================================
print("=" * 60)

print("n_instances_1 =", res_1["n_instances"])
print("mean_LCC_1 =", res_1["mean_LCC"])
print("var_LCC_1 =", res_1["var_LCC"])

print("n_instances_2 =", res_2["n_instances"])
print("mean_LCC_2 =", res_2["mean_LCC"])
print("var_LCC_2 =", res_2["var_LCC"])

print("=" * 60)

# S + I = 1 check
sum_states_1 = mean_f_1[:, 0] + mean_f_1[:, 1]

print("Max |S + I - 1|_1 =",
      np.max(np.abs(sum_states_1 - 1.0)))

# Var(S) = Var(I) check
var_diff_1 = var_f_total_1[:, 0] - var_f_total_1[:, 1]

print("Max |Var(S) - Var(I)|_1 =",
      np.max(np.abs(var_diff_1)))

print("=" * 60)

# S + I = 1 check
sum_states_2 = mean_f_2[:, 0] + mean_f_2[:, 1]

print("Max |S + I - 1|_2 =",
      np.max(np.abs(sum_states_2 - 1.0)))

# Var(S) = Var(I) check
var_diff_2 = var_f_total_2[:, 0] - var_f_total_2[:, 1]

print("Max |Var(S) - Var(I)|_2 =",
      np.max(np.abs(var_diff_2)))

print("=" * 60)

# =========================================================
# 1. FRACTIONS ± TOTAL STD
# =========================================================

# =========================================================
# 1. FRACTIONS ± TOTAL STD: SIM 1 vs SIM 2
# =========================================================

plt.figure(figsize=(8, 5))

for s in range(mean_f_1.shape[1]):

    # Simulation 1
    plt.plot(
        t,
        mean_f_1[:, s],
        label=f"Sim 1 - State {s}",
        linestyle="-"
    )

    plt.fill_between(
        t,
        mean_f_1[:, s] - std_f_total_1[:, s],
        mean_f_1[:, s] + std_f_total_1[:, s],
        alpha=0.2
    )

    # Simulation 2
    plt.plot(
        t,
        mean_f_2[:, s],
        label=f"Sim 2 - State {s}",
        linestyle="--"
    )

    plt.fill_between(
        t,
        mean_f_2[:, s] - std_f_total_2[:, s],
        mean_f_2[:, s] + std_f_total_2[:, s],
        alpha=0.2
    )

plt.xlabel("Time")
plt.ylabel("Fraction")
plt.title(f"Fractions ± total std comparison (N={Nv}, k={k})")

plt.legend()
plt.tight_layout()
plt.show()

# =========================================================
# 2. FRACTIONS: INTRA vs INTER VARIANCE
# =========================================================
# =========================================================
# VARIANCE DECOMPOSITION: SIM 1 vs SIM 2
# =========================================================

state_to_plot = 0

plt.figure(figsize=(8, 5))

# Simulation 1
plt.plot(
    t,
    var_f_intra_1[:, state_to_plot],
    label="Sim 1 - Intra-instance variance",
    linestyle="-"
)

plt.plot(
    t,
    var_f_inter_1[:, state_to_plot],
    label="Sim 1 - Inter-instance variance",
    linestyle="-"
)

plt.plot(
    t,
    var_f_total_1[:, state_to_plot],
    linewidth=2,
    label="Sim 1 - Total variance",
    linestyle="-"
)

# Simulation 2
plt.plot(
    t,
    var_f_intra_2[:, state_to_plot],
    label="Sim 2 - Intra-instance variance",
    linestyle="--"
)

plt.plot(
    t,
    var_f_inter_2[:, state_to_plot],
    label="Sim 2 - Inter-instance variance",
    linestyle="--"
)

plt.plot(
    t,
    var_f_total_2[:, state_to_plot],
    linewidth=2,
    label="Sim 2 - Total variance",
    linestyle="--"
)

plt.xlabel("Time")
plt.ylabel("Variance")

plt.title(
    f"Variance decomposition of state {state_to_plot}: Sim 1 vs Sim 2"
)

plt.legend()
plt.tight_layout()
plt.show()
# =========================================================
# 3. SKM CURVES (NON-EMPTY ONLY)
# =========================================================
# =========================================================
# NON-ZERO S_{k,m}(t) CURVES: SIM 1 vs SIM 2
# =========================================================

plt.figure(figsize=(10, 6))

Kmax = max(mean_skm_1.shape[1], mean_skm_2.shape[1])
Mmax = max(mean_skm_1.shape[2], mean_skm_2.shape[2])

for k_i in range(Kmax):

    for m_i in range(Mmax):

        # Simulation 1
        if k_i < mean_skm_1.shape[1] and m_i < mean_skm_1.shape[2]:
            y_1 = mean_skm_1[:, k_i, m_i]

            if not np.allclose(y_1, 0):
                plt.plot(
                    t,
                    y_1,
                    alpha=0.6,
                    linestyle="-",
                    label=f"Sim 1 - k={k_i}, m={m_i}"
                )

        # Simulation 2
        if k_i < mean_skm_2.shape[1] and m_i < mean_skm_2.shape[2]:
            y_2 = mean_skm_2[:, k_i, m_i]

            if not np.allclose(y_2, 0):
                plt.plot(
                    t,
                    y_2,
                    alpha=0.6,
                    linestyle="--",
                    label=f"Sim 2 - k={k_i}, m={m_i}"
                )

plt.xlabel("Time")
plt.ylabel(r"$s_{k,m}$")

plt.title(
    f"Non-zero $s_{{k,m}}(t)$ curves: Sim 1 vs Sim 2 (N={Nv}, k={k})"
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.show()

# =========================================================
# NON-ZERO I_{k,m}(t) CURVES: SIM 1 vs SIM 2
# =========================================================

plt.figure(figsize=(10, 6))

Kmax = max(mean_ikm_2.shape[1], mean_ikm_2.shape[1])
Mmax = max(mean_ikm_2.shape[2], mean_ikm_2.shape[2])

for k_i in range(Kmax):

    for m_i in range(Mmax):

        # Simulation 1
        if k_i < mean_ikm_2.shape[1] and m_i < mean_ikm_2.shape[2]:
            y_1 = mean_ikm_2[:, k_i, m_i]

            if not np.allclose(y_1, 0):
                plt.plot(
                    t,
                    y_1,
                    alpha=0.6,
                    linestyle="-",
                    label=f"Sim 1 - k={k_i}, m={m_i}"
                )

        # Simulation 2
        if k_i < mean_ikm_2.shape[1] and m_i < mean_ikm_2.shape[2]:
            y_2 = mean_ikm_2[:, k_i, m_i]

            if not np.allclose(y_2, 0):
                plt.plot(
                    t,
                    y_2,
                    alpha=0.6,
                    linestyle="--",
                    label=f"Sim 2 - k={k_i}, m={m_i}"
                )

plt.xlabel("Time")
plt.ylabel(r"$I_{k,m}$")

plt.title(
    f"Non-zero $I_{{k,m}}(t)$ curves: Sim 1 vs Sim 2 (N={Nv}, k={k})"
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.show()
# =========================================================
# 4. SKM CONSISTENCY CHECK
# =========================================================
'''
S_from_fractions = mean_f[:, 0]

S_from_skm = mean_skm.sum(axis=(1, 2))

diff = S_from_fractions - S_from_skm

plt.figure(figsize=(8, 5))

plt.plot(
    t,
    S_from_fractions,
    label="S from fractions"
)

plt.plot(
    t,
    S_from_skm,
    "--",
    label="S from Skm"
)

plt.xlabel("Time")
plt.ylabel("S")

plt.title("Consistency check")

plt.legend()
plt.tight_layout()
plt.show()
'''
# ---------------------------------------------------------
'''
plt.figure(figsize=(8, 4))

plt.plot(
    t,
    diff,
    color="black"
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel("Time")
plt.ylabel("Difference")

plt.title("Difference: S_fraction - sum(Skm)")

plt.tight_layout()
plt.show()

print("Max |S_fraction - sum(Skm)| =",
      np.max(np.abs(diff)))
'''
# =========================================================
# 5. VAR(S) - VAR(I)
# =========================================================
'''
plt.figure(figsize=(8, 4))

plt.plot(
    t,
    var_f_total[:, 0] - var_f_total[:, 1]
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel("Time")
plt.ylabel("Variance difference")

plt.title("Var(s) - Var(i)")

plt.tight_layout()
plt.show()


'''
# =========================================================
# 6. SKM TIME SLICES
# =========================================================
# =========================================================
# S_{k,m} DISTRIBUTION AT SELECTED TIMES: SIM 1 vs SIM 2
# =========================================================

plt.figure(figsize=(14, 7))

# keep track of all nonzero x positions
all_used_positions = set()
all_used_labels = {}

Kmax = max(mean_skm_1.shape[1], mean_skm_2.shape[1])
Mmax = max(mean_skm_1.shape[2], mean_skm_2.shape[2])

for t_target in times_to_plot:

    # closest time index
    idx = np.argmin(np.abs(t - t_target))
    t_real = t[idx]

    # =====================================================
    # Simulation 1
    # =====================================================
    S_slice_1 = mean_skm_1[idx]

    total_S_1 = S_slice_1.sum()

    x_vals_1 = []
    y_vals_1 = []

    for k_i in range(S_slice_1.shape[0]):

        for m_i in range(S_slice_1.shape[1]):

            val = S_slice_1[k_i, m_i]

            # skip zeros
            if np.isclose(val, 0):
                continue

            # map (k,m) -> x
            x = k_i * (Mmax + 1) + m_i

            x_vals_1.append(x)
            y_vals_1.append(val)

            # store used ticks
            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals_1,
        y_vals_1,
        marker="o",
        linewidth=1.5,
        markersize=4,
        linestyle="-",
        label=f"Sim 1 - t={t_real:.2f}, total S={total_S_1:.4f}"
    )

    # =====================================================
    # Simulation 2
    # =====================================================
    S_slice_2 = mean_skm_2[idx]

    total_S_2 = S_slice_2.sum()

    x_vals_2 = []
    y_vals_2 = []

    for k_i in range(S_slice_2.shape[0]):

        for m_i in range(S_slice_2.shape[1]):

            val = S_slice_2[k_i, m_i]

            # skip zeros
            if np.isclose(val, 0):
                continue

            # map (k,m) -> x
            x = k_i * (Mmax + 1) + m_i

            x_vals_2.append(x)
            y_vals_2.append(val)

            # store used ticks
            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals_2,
        y_vals_2,
        marker="s",
        linewidth=1.5,
        markersize=4,
        linestyle="--",
        label=f"Sim 2 - t={t_real:.2f}, total S={total_S_2:.4f}"
    )

plt.xlabel(r"$(k,m)$")
plt.ylabel(r"$s_{k,m}$")

plt.title(
    f"$s_{{k,m}}$ distribution at selected times: Sim 1 vs Sim 2 (N={Nv}, k={k})"
)

# only show ticks that actually appear
used_positions_sorted = sorted(all_used_positions)

plt.xticks(
    used_positions_sorted,
    [all_used_labels[x] for x in used_positions_sorted],
    rotation=90
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.show()


# NUMERICS

import numpy as np
from scipy.special import factorial, comb
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import time
from pathlib import Path
from datetime import datetime
import pandas as pd

# ---------------- Default parameters ----------------
defaults = {
    "N": 1000,
    "k": 5,
    "k_min": 3,
    "k_max": 20,
    "lmbd": 1.0,
    "rho0": 0.01,
    "t_end": 10.0,
    "num_t_points": 300
}

# ---------------- Ask user ----------------
print("Default parameters:")
for k, v in defaults.items():
    print(f"{k} = {v}")

use_defaults = input("Run with these parameters? (y/n): ").strip().lower()
if use_defaults == "":
    use_defaults = "y"

params = {}
if use_defaults == "y":
    params = defaults.copy()
else:
    for k, v in defaults.items():
        val = input(f"Enter {k} (default={v}): ").strip()
        if val == "":
            params[k] = v
        else:
            if k in ["N","k_min", "k_max", "num_t_points"]:
                params[k] = int(val)
            else:
                params[k] = float(val)

params = defaults.copy()
N = params["N"]
Ek = params["k"]
k_min = params["k_min"]
k_max = params["k_max"]
lmbd = params["lmbd"]
rho0 = params["rho0"]
t_end = params["t_end"]
num_t_points = params["num_t_points"]

# ---------------- Float precision ----------------

while True:
    float_bits = input("Choose float precision (32 or 64, default=64): ").strip()
    if float_bits == "":
        float_bits = 64
        break
    elif float_bits in ["32", "64"]:
        float_bits = int(float_bits)
        break
    else:
        print("Please enter 32 or 64.")

float_dtype = np.float32 if float_bits == 32 else np.float64
print(f"Using {float_bits}-bit floats.\n")

# ---------------- Degree distribution ----------------
kv = np.arange(k_min, k_max + 1)
Pk = Ek**kv / factorial(kv) * np.exp(-Ek)
Pk /= Pk.sum()
Pk = Pk.astype(float_dtype)


mk = np.sum(kv*Pk)

mask_kv_geq_1_i = kv >= 1

w_i =np.sum(Pk[mask_kv_geq_1_i] * kv[mask_kv_geq_1_i]*(kv[mask_kv_geq_1_i]-1))/mk


#print('w_i =', w_i)


z = Pk[0]

# ---------------- STATES ----------------
Nm = k_max + 1
Nc = Nm

# --- S: (k,m) ONLY ---
s_states = []
for k in range(k_min, k_max + 1):
    for m in range(k + 1):
        s_states.append((k, m))

# --- I: unchanged ---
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
kmm_s = (k_s - m_s).astype(float_dtype)
kmm_i = (k_i - m_i).astype(float_dtype)

F = (lmbd * m_s).astype(float_dtype)

Pk_dict = dict(zip(kv, Pk))
P_k_s = np.array([Pk_dict[k] for k in k_s], dtype=float_dtype)
n_k_s = N * P_k_s
P_k_i = np.array([Pk_dict[k] for k in k_i], dtype=float_dtype)

weighted_kmm_s = P_k_s * kmm_s
weighted_m_s = P_k_s * m_s
weighted_m_s2 = weighted_m_s * (m_s - 1) / 2


# ---------------- Lookup ----------------
s_lookup = {(k, m): i for i, (k, m) in enumerate(s_states)}
i_lookup = {(k, m): i for i, (k, m) in enumerate(i_states)}

# ---------------- Neighbor indices ----------------
idx_s_mm1 = np.full(Ns, -1, dtype=int)
for idx, (k, m) in enumerate(s_states):
    if m > 0:
        idx_s_mm1[idx] = s_lookup.get((k, m-1), -1)

idx_i_mm1 = np.full(Ni, -1, dtype=int)
for idx, (k, m) in enumerate(i_states):
    if m > 0:
        idx_i_mm1[idx] = i_lookup.get((k, m-1), -1)

# ---------------- S -> I mapping ----------------
idx_s_to_i = np.array([i_lookup[(k, m)] for k, m in s_states])

valid_s_mm1 = idx_s_mm1 >= 0
valid_i_mm1 = idx_i_mm1 >= 0

# ---------------- Initial conditions ----------------
s = np.zeros(Ns, dtype=float_dtype)
i = np.zeros(Ni, dtype=float_dtype)


s = ((1 - rho0)
    * comb(k_s, m_s)
    * rho0**m_s
    * (1 - rho0)**(kmm_s)
)


i = (rho0
    * comb(k_i, m_i)
    * rho0**m_i
    * (1 - rho0)**((k_i - m_i).astype(float_dtype))
)

# ---------------- checking initial conditions --------------------

s_total_init = np.sum(P_k_s * s)
i_total_init = np.sum(P_k_i * i)

total_init = s_total_init + i_total_init

print('Total sum check of initial conditions:')
print("Sum_k,m P(k) s_km =", s_total_init)
print("Sum_k,m,c P(k) i_kmc =", i_total_init)
print("Total =", total_init)

# ---------------- per-k normalization check of init ----------------

k_values = np.arange(k_min, k_max + 1)

max_dev = -1.0
max_k = None

for k in k_values:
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
si_per_i = np.sum(P_k_i * kmm_i * i) / E_per_N

si_diff = si_per_s - si_per_i

print("\nSI two-way check of initial conditions:")
print("Sum P(k) * m * s_km =", si_per_s)
print("Sum P(k) * (k-m) * i_kmc =", si_per_i)
print("Difference =", si_diff)

# ---------------- edge decomposition check ----------------

mk = np.sum(kv * Pk)   # <k>

# IMPORTANT: these are stub-based quantities → normalize by <k>, not <k>/2
norm = mk

# SS: S-S stubs
SS = np.sum(P_k_s * kmm_s * s) / norm

# SI: S-I stubs from S side
SI = np.sum(P_k_s * m_s * s) / norm

# II: I-I stubs
II = np.sum(P_k_i * m_i * i) / norm

total = SS + 2*SI + II

print("\nEdge/stub decomposition check (normalized):")
print("SS =", SS)
print("SI =", SI)
print("II =", II)
print("(SS + 2*SI + II)/<k> =", total)
print("Deviation from 1 =", total - 1.0)

# ---------------- 3-point decomposition check ----------------

tri = np.sum(kv*(kv-1) / 2 * Pk)   # <k>

# IMPORTANT: these are stub-based quantities → normalize by <k>, not <k>/2
norm_3 = tri

SSS = np.sum(P_k_s * s * kmm_s * (kmm_s - 1) / 2) / norm_3
SSI = np.sum(P_k_s * s * kmm_s * m_s) / norm_3
ISI = np.sum(P_k_s * s * m_s * (m_s - 1) / 2) / norm_3

SIS = np.sum(P_k_i * i * kmm_i * (kmm_i - 1) / 2) / norm_3
SII = np.sum(P_k_i * i * kmm_i * m_i) / norm_3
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


# ---------------- How to match the LCC scenario? -> Just "find" the <N_LCC> and work solely with k>=1. ----------------
# ---------------- Just remember that the current P(k) is normalized on 1 <= k_min <= k <= k_max, 
#                  so not even the crudest N_LCC = N(1-P(0)) approx where all k>=1 nodes are in the same component can be dumped,
#                  fix the P(k) thing. ----------------

# ---------------- ODE ----------------
def dX_dt(t, X):
    s_vec = X[:Ns]
    i_vec = X[Ns:Ns+Ni]

    denom_s = np.sum(weighted_kmm_s * s_vec)
    denom_i = np.sum(P_k_s * m_s * s_vec)

    beta_s = np.sum(weighted_kmm_s * s_vec * F) / denom_s if denom_s > 0 else 0.0
    beta_i = np.sum(P_k_s * m_s * s_vec * F) / denom_i if denom_i > 0 else 0.0

    # --- S ---
    sdot = np.zeros_like(s_vec)
    sdot -= s_vec * F
    sdot -= s_vec * (kmm_s * beta_s)
    sdot[valid_s_mm1] += beta_s * (kmm_s[valid_s_mm1] + 1) * s_vec[idx_s_mm1[valid_s_mm1]]

    # --- I ---
    idot = np.zeros_like(i_vec)

    np.add.at(idot,
            idx_s_to_i,
            F * s_vec)

    idot -= i_vec * (kmm_i * beta_i)
    idot[valid_i_mm1] += beta_i * (kmm_i[valid_i_mm1] + 1) * i_vec[idx_i_mm1[valid_i_mm1]]

    # observables
    total_s = np.sum(P_k_s * s_vec)
    total_i = np.sum(P_k_i * i_vec)
    total_si = np.sum(weighted_m_s * s_vec)
    total_isi = np.sum(weighted_m_s*(m_s-1)*s_vec)/2.0

    
    mask_m_geq_1_s = m_s >= 2
    mask_k_geq_1_s = k_s >= 2
    mask_k_geq_1_i = k_i >= 2

    first_sum = np.sum(
        P_k_s[mask_m_geq_1_s]*N * m_s[mask_m_geq_1_s] * (m_s[mask_m_geq_1_s] - 1) * s_vec[mask_m_geq_1_s]
        )

    second_sum = np.sum(
        -2*P_k_s[mask_k_geq_1_s] * N * m_s[mask_k_geq_1_s] * s_vec[mask_k_geq_1_s]  * w_i * total_i
        )
    
    second_sum_old = np.sum(
        -2*P_k_s[mask_k_geq_1_s] * N * m_s[mask_k_geq_1_s] * s_vec[mask_k_geq_1_s] * (k_s[mask_k_geq_1_s]-1) * total_i
        )
    
    third_sum = np.sum(
        P_k_s * N * m_s * s_vec
        )
    
    fourth_sum = np.sum(2*N*P_k_i*m_i*i_vec*kmm_i)

    fifth_sum = -2*N*np.sum(P_k_i[mask_k_geq_1_i]*kmm_i[mask_k_geq_1_i]*(k_i[mask_k_geq_1_i]-1)*i_vec[mask_k_geq_1_i])*total_i


    var_s_dot = np.sum(P_k_s*F*s_vec)-2*np.sum(P_k_s*F*s_vec*(1-s_vec))/N
    var_s_dot_old = first_sum + second_sum + third_sum + fourth_sum + fifth_sum

    return np.concatenate([sdot, idot, [ var_s_dot, var_s_dot_old]])

# ---------------- Solve ----------------
X0 = np.concatenate([s, i, [0.0, 0.0]])  # 0.0 = Append initial variance of s(t)
t_eval = np.linspace(0, t_end, num_t_points, dtype=float_dtype)

sol = solve_ivp(dX_dt, (0, t_end), X0, t_eval=t_eval)

# ---------------- Extract ----------------
offset = Ns + Ni
s_sol = sol.y[:Ns]
i_sol = sol.y[Ns:offset]
var_sol = sol.y[offset] / N
var_sol_old = sol.y[offset+1] / N

total_s_t = np.sum(s_sol * P_k_s[:, None], axis=0)
total_i_t = np.sum(i_sol * P_k_i[:, None], axis=0)
print("last total_s_t =", total_s_t[-1])

# =========================================================
# MEAN COMPARISON (SIM vs NUM)
# =========================================================

plt.figure(figsize=(9, 5))

# NUM reconstruction
total_s_num = np.sum(s_sol * P_k_s[:, None], axis=0)
total_i_num = np.sum(i_sol * P_k_i[:, None], axis=0)

# SIM 1 means
plt.plot(
    t,
    mean_f_1[:, 0],
    color="blue",
    linestyle="-",
    label="S (SIM 1)"
)

plt.plot(
    t,
    mean_f_1[:, 1],
    color="red",
    linestyle="-",
    label="I (SIM 1)"
)

# SIM 1 variance bands
plt.fill_between(
    t,
    mean_f_1[:, 0] - std_f_total_1[:, 0],
    mean_f_1[:, 0] + std_f_total_1[:, 0],
    color="blue",
    alpha=0.15
)

plt.fill_between(
    t,
    mean_f_1[:, 1] - std_f_total_1[:, 1],
    mean_f_1[:, 1] + std_f_total_1[:, 1],
    color="red",
    alpha=0.15
)

# SIM 2 means
plt.plot(
    t,
    mean_f_2[:, 0],
    color="blue",
    linestyle="-.",
    label="S (SIM 2)"
)

plt.plot(
    t,
    mean_f_2[:, 1],
    color="red",
    linestyle="-.",
    label="I (SIM 2)"
)

# SIM 2 variance bands
plt.fill_between(
    t,
    mean_f_2[:, 0] - std_f_total_2[:, 0],
    mean_f_2[:, 0] + std_f_total_2[:, 0],
    color="blue",
    alpha=0.15
)

plt.fill_between(
    t,
    mean_f_2[:, 1] - std_f_total_2[:, 1],
    mean_f_2[:, 1] + std_f_total_2[:, 1],
    color="red",
    alpha=0.15
)

# NUM means
plt.plot(
    sol.t,
    total_s_num,
    color="blue",
    linestyle="--",
    label="S (NUM)"
)

plt.plot(
    sol.t,
    total_i_num,
    color="red",
    linestyle="--",
    label="I (NUM)"
)

plt.xlabel("Time")
plt.ylabel("Fraction")
plt.title("Mean dynamics: SIM 1 vs SIM 2 vs NUM")
plt.legend()
plt.tight_layout()
plt.show()


##############


# =========================================================
# COMPARE s(1-s)/N WITH INTER-INSTANCE VARIANCE
# =========================================================

# ---------------------------------------------------------
# SIMULATION inter-instance variance of S
# ---------------------------------------------------------
intervar_sim_1 = var_f_inter_1[:, 0]
intervar_sim_2 = var_f_inter_2[:, 0]

######################################

s_sol_k = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)
i_sol_k = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)

for a, k_val in enumerate(kv):
    mask = (k_s == k_val)
    s_sol_k[a, :] = np.sum(s_sol[mask, :], axis=0)
    i_sol_k[a, :] = np.sum(i_sol[mask, :], axis=0)

check_1 = s_sol_k + i_sol_k - 1.0

print('check 1:', np.max(np.abs(check_1)))

total_s_from_sk = np.sum(Pk[:, None] * s_sol_k, axis=0)

print("max difference sum_k s_k - s=",
      np.max(np.abs(total_s_from_sk - total_s_t)))


phi_s_k = s_sol_k

A_k_t = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)

for a, k_val in enumerate(kv):
    mask = (k_s == k_val)

    if k_val > 0:
        A_k_t[a, :] = np.sum((k_val - m_s[mask])[:, None] * s_sol[mask, :], axis=0) / k_val

psi_s_k = A_k_t


# =========================================================
# E_{k,k'}
# =========================================================

# number of nodes of degree k
n_k = N * Pk

# number of stubs coming from degree-k nodes
stubs_k = kv * n_k

# total number of stubs
M = np.sum(stubs_k)

# diagonal E_{k,k}: expected number of edges between degree-k nodes
Ekk_diag = stubs_k * (stubs_k - 1) /  (M - 1) # /2

# E_{k,k} * psi_s_k(t)^2
Ekk_psi2_k_t = Ekk_diag[:, None] * psi_s_k**2

Ekk_phi2_k_t = Ekk_diag[:, None] * phi_s_k**2

# =========================================================
# Full E_{k,k'} matrix
# =========================================================

K = len(kv)

Ekk = np.zeros((K, K), dtype=float_dtype)

for a in range(K):
    for b in range(K):

        if a == b:
            # same degree class: E_{k,k}
            Ekk[a, b] = stubs_k[a] * (stubs_k[a] - 1) /  (M - 1) # /2
        else:
            # different degree classes: E_{k,k'}
            Ekk[a, b] = stubs_k[a] * stubs_k[b] / (M - 1)


# =========================================================
# Off-diagonal sum:
# sum_{k,k', k != k'} E_{k,k'} (psi_k psi_k' - phi_k phi_k')
# =========================================================

offdiag_mask = ~np.eye(K, dtype=bool)

Ekk_off = np.where(offdiag_mask, Ekk, 0.0)

offdiag_sum_t = (
    np.einsum("ab,at,bt->t", Ekk_off, psi_s_k, psi_s_k)
    -
    np.einsum("ab,at,bt->t", Ekk_off, phi_s_k, phi_s_k)
)

Ekk_psi2_k_t_off_sum = np.einsum("ab,at,bt->t", Ekk_off, psi_s_k, psi_s_k)
Ekk_phi2_k_t_off_sum = np.einsum("ab,at,bt->t", Ekk_off, phi_s_k, phi_s_k)

var_test = (
    N * total_s_t * (1 - total_s_t)
    + Ekk_psi2_k_t.sum(axis=0)
    - Ekk_phi2_k_t.sum(axis=0)
    + offdiag_sum_t
)


# =========================================================
# Compare var_test with binomial baseline and inter variance
# =========================================================

# binomial variance baseline
binomial_t = total_s_t * (1.0 - total_s_t) / N

# simulation intra-instance variance of S
intra_sim_t_1 = var_f_intra_1[:, 0]
intra_sim_t_2 = var_f_intra_2[:, 0]

# If var_test is built from counts / edge counts, put it on fraction-variance scale
var_test_scaled = var_test / N**2

plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    var_test_scaled,
    linewidth=2,
    label=r"var_test / $N^2$ THIS ONE"
)

plt.plot(
    sol.t,
    binomial_t,
    "--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.plot(
    t,
    intervar_sim_1,
    ":",
    linewidth=2,
    label="Simulation 1 inter variance"
)

plt.plot(
    t,
    intervar_sim_2,
    "-.",
    linewidth=2,
    label="Simulation 2 inter variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test vs binomial baseline vs inter variance")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    total_s_t / N,
    linewidth=2,
    label=r"$N$ total_s_t / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_psi2_k_t.sum(axis=0) / N**2,
    linewidth=2,
    label=r"Ekk_psi2_k_t.sum(axis=0) / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_phi2_k_t.sum(axis=0) / N**2,
    linewidth=2,
    label=r"Ekk_phi2_k_t.sum(axis=0) / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_psi2_k_t_off_sum / N**2,
    linewidth=2,
    label=r"Ekk_psi2_k_t_off_sum / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_phi2_k_t_off_sum / N**2,
    linewidth=2,
    label=r"Ekk_phi2_k_t_off_sum / $N**2$"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


############# var asymetric closure

s_sol_k_no_mbar0 = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)

for a, k_val in enumerate(kv):
    mask = (k_s == k_val) & (m_s != k_s) # only m<k, i.e., k-m>=1
    s_sol_k_no_mbar0[a, :] = np.sum(s_sol[mask, :], axis=0)

kSS = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)
kIS = np.zeros((len(kv), len(sol.t)), dtype=float_dtype)

for a, k_val in enumerate(kv):
    mask_s = (k_s == k_val)
    mask_i = (k_i == k_val)

    kSS[a, :] = np.sum(
        (k_val - m_s[mask_s])[:, None] * s_sol[mask_s, :],
        axis=0
    )

    kIS[a, :] = np.sum(
        (k_val - m_i[mask_i])[:, None] * i_sol[mask_i, :],
        axis=0
    )

kS = kSS + kIS

G = s_sol_k_no_mbar0

Gnbr = np.zeros_like(kS)
np.divide(kSS, kS, out=Gnbr, where=(kS != 0))


offdiag_sum_t_v2 = (
    np.einsum("ab,at,bt->t", Ekk_off, G, Gnbr)
    -
    np.einsum("ab,at,bt->t", Ekk_off, phi_s_k, phi_s_k)
)

diag_sum_t_v2 = (
    (Ekk_diag[:, None] * G * Gnbr).sum(axis=0)
    -
    (Ekk_diag[:, None] * phi_s_k**2).sum(axis=0)
)

var_test_2 = (
    N * total_s_t * (1 - total_s_t)
    + offdiag_sum_t_v2 / 2.0
    + diag_sum_t_v2 / 2.0
) / N**2


plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    var_test_2,
    linewidth=2,
    label=r"var_test_2 / $N^2$"
)

plt.plot(
    sol.t,
    binomial_t,
    "--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.plot(
    t,
    intervar_sim_1,
    ":",
    linewidth=2,
    label="Simulation 1 inter variance"
)

plt.plot(
    t,
    intervar_sim_2,
    "-.",
    linewidth=2,
    label="Simulation 2 inter variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test_2 vs binomial baseline vs inter variance")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =========================================================
# Degree-resolved binomial contribution:
# sum_k P(k) s_k(t) [1 - s_k(t)] / N
# =========================================================

degree_binomial_t = np.sum(
    Pk[:, None] * s_sol_k * (1.0 - s_sol_k),
    axis=0
) / N

# Usual global binomial baseline:
# s(t)[1-s(t)]/N
binomial_t = total_s_t * (1.0 - total_s_t) / N

# Simulation inter-instance variance
intervar_sim_1 = var_f_inter_1[:, 0]
intervar_sim_2 = var_f_inter_2[:, 0]


plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    degree_binomial_t,
    linewidth=2,
    label=r"$\sum_k P(k)\,s_k(1-s_k)/N$"
)

plt.plot(
    sol.t,
    binomial_t,
    "--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.plot(
    t,
    intervar_sim_1,
    ":",
    linewidth=2,
    label="Simulation 1 inter variance"
)

plt.plot(
    t,
    intervar_sim_2,
    "-.",
    linewidth=2,
    label="Simulation 2 inter variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title(r"Degree-resolved binomial term vs global binomial vs simulation inter variance")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# var_f_total


plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    var_test_2 * 10,
    linewidth=2,
    label=r"var_test_2 / $N^2 *10$"
)

plt.plot(
    sol.t,
    binomial_t,
    "--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.plot(
    t,
    intervar_sim_1,
    ":",
    linewidth=2,
    label="Simulation 1 inter variance"
)

plt.plot(
    t,
    intervar_sim_2,
    "-.",
    linewidth=2,
    label="Simulation 2 inter variance"
)

plt.plot(
    t,
    var_f_total_1[:, 0],
    ":",
    linewidth=2,
    label="Simulation 1 total variance"
)

plt.plot(
    t,
    var_f_total_2[:, 0],
    "-.",
    linewidth=2,
    label="Simulation 2 total variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test_2 vs binomial baseline vs simulation variances")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================================
# DIFFERENCE: INTER VARIANCE SIM 1 - SIM 2
# =========================================================

state_to_plot = 0

diff_var_inter = (
    var_f_inter_1[:, state_to_plot]
    -
    var_f_inter_2[:, state_to_plot]
)

plt.figure(figsize=(8, 5))

plt.plot(
    t,
    diff_var_inter,
    linewidth=2,
    label="Sim 1 - Sim 2"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Time")
plt.ylabel("Inter-instance variance difference")

plt.title(
    f"Difference in inter-instance variance for state {state_to_plot}: Sim 1 - Sim 2"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================================
# DIFFERENCE: INTRA VARIANCE SIM 1 - SIM 2
# =========================================================

state_to_plot = 0

diff_var_intra = (
    var_f_intra_1[:, state_to_plot]
    -
    var_f_intra_2[:, state_to_plot]
)

plt.figure(figsize=(8, 5))

plt.plot(
    t,
    diff_var_intra,
    linewidth=2,
    label="Sim 1 - Sim 2"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Time")
plt.ylabel("Intra-instance variance difference")

plt.title(
    f"Difference in intra-instance variance for state {state_to_plot}: Sim 1 - Sim 2"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



#########



plt.figure(figsize=(8, 5))

plt.plot(
    t,
    var_f_intra_1,
    linewidth=2,
    label="Sim 1"
)

plt.plot(
    t,
    var_f_intra_2,
    linewidth=2,
    label="Sim 2"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Time")
plt.ylabel("Intra-instance variance comparison")

plt.title(
    f"Comparison intra-instance variance for state {state_to_plot}: Sim 1 vs Sim 2"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


########################################

state_to_plot = 0

plt.figure(figsize=(8, 5))

plt.plot(
    t,
    var_f_intra_1[:, state_to_plot],
    linewidth=2,
    label="Sim 1 (abs num) intra"
)


plt.plot(
    t,
    var_f_intra_2[:, state_to_plot],
    linewidth=2,
    label="Sim 2 (prob) intra"
)
plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Time")
plt.ylabel("Intra-instance variance difference")

plt.title(
    f"Difference in intra-instance variance for state {state_to_plot}: Sim 1 - Sim 2"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

########################################


plt.figure(figsize=(8, 5))



plt.plot(
    t,
    intervar_sim_1,
    ":",
    linewidth=2,
    label="Simulation 1 inter variance"
)

plt.plot(
    t,
    intervar_sim_2,
    "-.",
    linewidth=2,
    label="Simulation 2 inter variance"
)



plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


######################################

# =========================================================
# S_{k,m} TIME SLICES: SIMULATION vs NUMERICS
# =========================================================

# Reconstruct numerical S_{k,m}(t) on the same scale as mean_skm:
# mean_skm sums over k,m to total S(t), so NUM must be P(k) * s_{k,m}(t)
Kmax_num = int(np.max(k_s)) + 1
Mmax_num = int(np.max(m_s)) + 1

mean_skm_num = np.zeros(
    (len(sol.t), Kmax_num, Mmax_num),
    dtype=float_dtype
)

for a, (k_val, m_val) in enumerate(s_states):
    mean_skm_num[:, k_val, m_val] = P_k_s[a] * s_sol[a, :]


# ---------------------------------------------------------
# Plot selected time slices
# ---------------------------------------------------------

plt.figure(figsize=(14, 7))

all_used_positions = set()
all_used_labels = {}

Kmax = max(
    mean_skm_1.shape[1],
    mean_skm_2.shape[1],
    mean_skm_num.shape[1]
)

Mmax = max(
    mean_skm_1.shape[2],
    mean_skm_2.shape[2],
    mean_skm_num.shape[2]
)

for t_target in times_to_plot:

    # closest simulation time
    idx_sim = np.argmin(np.abs(t - t_target))
    t_sim_real = t[idx_sim]

    # closest numerical time
    idx_num = np.argmin(np.abs(sol.t - t_target))
    t_num_real = sol.t[idx_num]

    # =====================================================
    # SIM 1
    # =====================================================
    S_slice_1 = mean_skm_1[idx_sim]
    total_S_1 = S_slice_1.sum()

    x_vals_1 = []
    y_vals_1 = []

    for k_i in range(S_slice_1.shape[0]):
        for m_i in range(S_slice_1.shape[1]):

            val = S_slice_1[k_i, m_i]

            if np.isclose(val, 0):
                continue

            x = k_i * (Mmax + 1) + m_i

            x_vals_1.append(x)
            y_vals_1.append(val)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals_1,
        y_vals_1,
        marker="o",
        linewidth=1.5,
        markersize=4,
        linestyle="-",
        label=f"SIM 1 - t={t_sim_real:.2f}, total S={total_S_1:.4f}"
    )

    # =====================================================
    # SIM 2
    # =====================================================
    S_slice_2 = mean_skm_2[idx_sim]
    total_S_2 = S_slice_2.sum()

    x_vals_2 = []
    y_vals_2 = []

    for k_i in range(S_slice_2.shape[0]):
        for m_i in range(S_slice_2.shape[1]):

            val = S_slice_2[k_i, m_i]

            if np.isclose(val, 0):
                continue

            x = k_i * (Mmax + 1) + m_i

            x_vals_2.append(x)
            y_vals_2.append(val)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals_2,
        y_vals_2,
        marker="s",
        linewidth=1.5,
        markersize=4,
        linestyle="--",
        label=f"SIM 2 - t={t_sim_real:.2f}, total S={total_S_2:.4f}"
    )

    # =====================================================
    # NUMERICS
    # =====================================================
    S_slice_num = mean_skm_num[idx_num]
    total_S_num = S_slice_num.sum()

    x_vals_num = []
    y_vals_num = []

    for k_i in range(S_slice_num.shape[0]):
        for m_i in range(S_slice_num.shape[1]):

            val = S_slice_num[k_i, m_i]

            if np.isclose(val, 0):
                continue

            x = k_i * (Mmax + 1) + m_i

            x_vals_num.append(x)
            y_vals_num.append(val)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals_num,
        y_vals_num,
        marker="^",
        linewidth=2.0,
        markersize=5,
        linestyle=":",
        label=f"NUM - t={t_num_real:.2f}, total S={total_S_num:.4f}"
    )


plt.xlabel(r"$(k,m)$")
plt.ylabel(r"$s_{k,m}$")

plt.title(
    rf"$s_{{k,m}}$ time slices: SIM 1 vs SIM 2 vs NUM "
    rf"$(N={Nv}, \langle k \rangle={Ek})$"
)

used_positions_sorted = sorted(all_used_positions)

plt.xticks(
    used_positions_sorted,
    [all_used_labels[x] for x in used_positions_sorted],
    rotation=90
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# DIFFERENCE IN S_{k,m} TIME SLICES: SIM - NUM
# =========================================================
# HERE 
plt.figure(figsize=(14, 7))

all_used_positions = set()
all_used_labels = {}

for t_target in times_to_plot:

    idx_sim = np.argmin(np.abs(t - t_target))
    idx_num = np.argmin(np.abs(sol.t - t_target))

    t_sim_real = t[idx_sim]
    t_num_real = sol.t[idx_num]

    S_slice_1 = mean_skm_1[idx_sim]
    S_slice_2 = mean_skm_2[idx_sim]
    S_slice_num = mean_skm_num[idx_num]

    Kmax = max(S_slice_1.shape[0], S_slice_2.shape[0], S_slice_num.shape[0])
    Mmax = max(S_slice_1.shape[1], S_slice_2.shape[1], S_slice_num.shape[1])

    diff_1 = []
    diff_2 = []
    x_vals = []

    for k_i in range(Kmax):
        for m_i in range(Mmax):

            val_1 = S_slice_1[k_i, m_i] if (
                k_i < S_slice_1.shape[0] and m_i < S_slice_1.shape[1]
            ) else 0.0

            val_2 = S_slice_2[k_i, m_i] if (
                k_i < S_slice_2.shape[0] and m_i < S_slice_2.shape[1]
            ) else 0.0

            val_num = S_slice_num[k_i, m_i] if (
                k_i < S_slice_num.shape[0] and m_i < S_slice_num.shape[1]
            ) else 0.0

            if (
                np.isclose(val_1, 0)
                and np.isclose(val_2, 0)
                and np.isclose(val_num, 0)
            ):
                continue

            x = k_i * (Mmax + 1) + m_i

            x_vals.append(x)
            diff_1.append(val_1 - val_num)
            diff_2.append(val_2 - val_num)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals,
        diff_1,
        marker="o",
        linestyle="-",
        linewidth=1.5,
        markersize=4,
        label=f"SIM 1 - NUM, t_sim={t_sim_real:.2f}, t_num={t_num_real:.2f}"
    )

    plt.plot(
        x_vals,
        diff_2,
        marker="s",
        linestyle="--",
        linewidth=1.5,
        markersize=4,
        label=f"SIM 2 - NUM, t_sim={t_sim_real:.2f}, t_num={t_num_real:.2f}"
    )


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel(r"$(k,m)$")
plt.ylabel(r"$s_{k,m}^{SIM} - s_{k,m}^{NUM}$")

plt.title(
    rf"Difference in $s_{{k,m}}$ time slices: SIM - NUM "
    rf"$(N={Nv}, \langle k \rangle={Ek})$"
)

used_positions_sorted = sorted(all_used_positions)

plt.xticks(
    used_positions_sorted,
    [all_used_labels[x] for x in used_positions_sorted],
    rotation=90
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# RELATIVE ERROR LISTS IN S_{k,m} TIME SLICES
#   1) (NUM - SIM) / SIM
#   2) (NUM - SIM) / NUM
# =========================================================

eps_rel = 1e-14

records_sim1_over_sim = []
records_sim2_over_sim = []

records_sim1_over_num = []
records_sim2_over_num = []


def safe_get(A, k_i, m_i):
    if k_i < A.shape[0] and m_i < A.shape[1]:
        return A[k_i, m_i]
    return 0.0


for t_target in times_to_plot:

    idx_sim = np.argmin(np.abs(t - t_target))
    idx_num = np.argmin(np.abs(sol.t - t_target))

    t_sim_real = t[idx_sim]
    t_num_real = sol.t[idx_num]

    S_slice_1 = mean_skm_1[idx_sim]
    S_slice_2 = mean_skm_2[idx_sim]
    S_slice_num = mean_skm_num[idx_num]

    Kmax = max(S_slice_1.shape[0], S_slice_2.shape[0], S_slice_num.shape[0])
    Mmax = max(S_slice_1.shape[1], S_slice_2.shape[1], S_slice_num.shape[1])

    for k_i in range(Kmax):
        for m_i in range(Mmax):

            val_1 = safe_get(S_slice_1, k_i, m_i)
            val_2 = safe_get(S_slice_2, k_i, m_i)
            val_num = safe_get(S_slice_num, k_i, m_i)

            if (
                np.isclose(val_1, 0)
                and np.isclose(val_2, 0)
                and np.isclose(val_num, 0)
            ):
                continue

            # =====================================================
            # SIM 1 errors
            # =====================================================

            diff_1 = val_num - val_1

            if abs(val_1) > eps_rel:
                rel_over_sim_1 = diff_1 / val_1

                records_sim1_over_sim.append({
                    "t_target": t_target,
                    "t_sim": t_sim_real,
                    "t_num": t_num_real,
                    "k": k_i,
                    "m": m_i,
                    "val_sim": val_1,
                    "val_num": val_num,
                    "diff": diff_1,
                    "rel_error": rel_over_sim_1,
                    "abs_rel_error": abs(rel_over_sim_1),
                })

            if abs(val_num) > eps_rel:
                rel_over_num_1 = diff_1 / val_num

                records_sim1_over_num.append({
                    "t_target": t_target,
                    "t_sim": t_sim_real,
                    "t_num": t_num_real,
                    "k": k_i,
                    "m": m_i,
                    "val_sim": val_1,
                    "val_num": val_num,
                    "diff": diff_1,
                    "rel_error": rel_over_num_1,
                    "abs_rel_error": abs(rel_over_num_1),
                })

            # =====================================================
            # SIM 2 errors
            # =====================================================

            diff_2 = val_num - val_2

            if abs(val_2) > eps_rel:
                rel_over_sim_2 = diff_2 / val_2

                records_sim2_over_sim.append({
                    "t_target": t_target,
                    "t_sim": t_sim_real,
                    "t_num": t_num_real,
                    "k": k_i,
                    "m": m_i,
                    "val_sim": val_2,
                    "val_num": val_num,
                    "diff": diff_2,
                    "rel_error": rel_over_sim_2,
                    "abs_rel_error": abs(rel_over_sim_2),
                })

            if abs(val_num) > eps_rel:
                rel_over_num_2 = diff_2 / val_num

                records_sim2_over_num.append({
                    "t_target": t_target,
                    "t_sim": t_sim_real,
                    "t_num": t_num_real,
                    "k": k_i,
                    "m": m_i,
                    "val_sim": val_2,
                    "val_num": val_num,
                    "diff": diff_2,
                    "rel_error": rel_over_num_2,
                    "abs_rel_error": abs(rel_over_num_2),
                })


def print_top_5(records, title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    if len(records) == 0:
        print("No valid records.")
        return

    records_sorted = sorted(
        records,
        key=lambda r: r["abs_rel_error"],
        reverse=True
    )

    for rank, r in enumerate(records_sorted[:5], start=1):
        print(
            f"{rank:2d}. "
            f"t_target={r['t_target']:.6g}, "
            f"t_sim={r['t_sim']:.6g}, "
            f"t_num={r['t_num']:.6g}, "
            f"(k,m)=({r['k']},{r['m']}), "
            f"val_sim={r['val_sim']:.12e}, "
            f"val_num={r['val_num']:.12e}, "
            f"diff={r['diff']:.12e}, "
            f"rel_error={r['rel_error']:.12e}, "
            f"abs_rel_error={r['abs_rel_error']:.12e}"
        )


print_top_5(
    records_sim1_over_sim,
    "SIM 1: biggest |(NUM - SIM 1) / SIM 1|"
)

print_top_5(
    records_sim1_over_num,
    "SIM 1: biggest |(NUM - SIM 1) / NUM|"
)

print_top_5(
    records_sim2_over_sim,
    "SIM 2: biggest |(NUM - SIM 2) / SIM 2|"
)

print_top_5(
    records_sim2_over_num,
    "SIM 2: biggest |(NUM - SIM 2) / NUM|"
)

# =========================================================
# I_{k,m} TIME SLICES: SIMULATION vs NUMERICS
# =========================================================

# Reconstruct numerical I_{k,m}(t) on the same scale as mean_ikm:
# mean_ikm sums over k,m to total I(t), so NUM must be P(k) * i_{k,m}(t)

Kmax_num = int(np.max(i_states[:, 0])) + 1
Mmax_num = int(np.max(i_states[:, 1])) + 1

mean_ikm_num = np.zeros(
    (len(sol.t), Kmax_num, Mmax_num),
    dtype=float_dtype
)

for a, (k_val, m_val) in enumerate(i_states):
    mean_ikm_num[:, k_val, m_val] = P_k_i[a] * i_sol[a, :]





has_ikm_2 = "mean_ikm_2" in globals()

if not has_ikm_2:
    raise NameError(
        "mean_ikm_2 is not defined. Make sure res_2 contains mean_ikm "
        "and that you unpacked it before this block."
    )


# ---------------------------------------------------------
# Plot selected time slices
# ---------------------------------------------------------

plt.figure(figsize=(14, 7))

all_used_positions = set()
all_used_labels = {}

shape_candidates_K = [
    mean_ikm_2.shape[1],
    mean_ikm_num.shape[1]
]

shape_candidates_M = [
    mean_ikm_2.shape[2],
    mean_ikm_num.shape[2]
]



Kmax = max(shape_candidates_K)
Mmax = max(shape_candidates_M)

for t_target in times_to_plot:

    # closest simulation time
    idx_sim = np.argmin(np.abs(t - t_target))
    t_sim_real = t[idx_sim]

    # closest numerical time
    idx_num = np.argmin(np.abs(sol.t - t_target))
    t_num_real = sol.t[idx_num]


    # =====================================================
    # SIM 2
    # =====================================================
    I_slice_2 = mean_ikm_2[idx_sim]
    total_I_2 = I_slice_2.sum()

    x_vals_2 = []
    y_vals_2 = []

    for k_idx in range(I_slice_2.shape[0]):
        for m_idx in range(I_slice_2.shape[1]):

            val = I_slice_2[k_idx, m_idx]

            if np.isclose(val, 0):
                continue

            x = k_idx * (Mmax + 1) + m_idx

            x_vals_2.append(x)
            y_vals_2.append(val)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_idx},{m_idx})"

    plt.plot(
        x_vals_2,
        y_vals_2,
        marker="s",
        linewidth=1.5,
        markersize=4,
        linestyle="--",
        label=f"SIM 2 - t={t_sim_real:.2f}, total I={total_I_2:.4f}"
    )

    # =====================================================
    # NUMERICS
    # =====================================================
    I_slice_num = mean_ikm_num[idx_num]
    total_I_num = I_slice_num.sum()

    x_vals_num = []
    y_vals_num = []

    for k_idx in range(I_slice_num.shape[0]):
        for m_idx in range(I_slice_num.shape[1]):

            val = I_slice_num[k_idx, m_idx]

            if np.isclose(val, 0):
                continue

            x = k_idx * (Mmax + 1) + m_idx

            x_vals_num.append(x)
            y_vals_num.append(val)

            all_used_positions.add(x)
            all_used_labels[x] = f"({k_idx},{m_idx})"

    plt.plot(
        x_vals_num,
        y_vals_num,
        marker="^",
        linewidth=2.0,
        markersize=5,
        linestyle=":",
        label=f"NUM - t={t_num_real:.2f}, total I={total_I_num:.4f}"
    )


plt.xlabel(r"$(k,m)$")
plt.ylabel(r"$I_{k,m}$")

plt.title(
    rf"$I_{{k,m}}$ time slices: SIM vs NUM "
    rf"$(N={Nv}, \langle k \rangle={Ek})$"
)

used_positions_sorted = sorted(all_used_positions)

plt.xticks(
    used_positions_sorted,
    [all_used_labels[x] for x in used_positions_sorted],
    rotation=90
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# DIFFERENCE IN I_{k,m} TIME SLICES: SIM - NUM
# =========================================================

plt.figure(figsize=(14, 7))

all_used_positions = set()
all_used_labels = {}

for t_target in times_to_plot:

    idx_sim = np.argmin(np.abs(t - t_target))
    idx_num = np.argmin(np.abs(sol.t - t_target))

    t_sim_real = t[idx_sim]
    t_num_real = sol.t[idx_num]

    I_slice_2 = mean_ikm_2[idx_sim]
    I_slice_num = mean_ikm_num[idx_num]

    slice_candidates_K = [
        I_slice_2.shape[0],
        I_slice_num.shape[0]
    ]

    slice_candidates_M = [
        I_slice_2.shape[1],
        I_slice_num.shape[1]
    ]


    Kmax_slice = max(slice_candidates_K)
    Mmax_slice = max(slice_candidates_M)

    x_vals = []



    diff_2 = []

    for k_idx in range(Kmax_slice):
        for m_idx in range(Mmax_slice):

            val_2 = I_slice_2[k_idx, m_idx] if (
                k_idx < I_slice_2.shape[0]
                and m_idx < I_slice_2.shape[1]
            ) else 0.0

            val_num = I_slice_num[k_idx, m_idx] if (
                k_idx < I_slice_num.shape[0]
                and m_idx < I_slice_num.shape[1]
            ) else 0.0



            if (
                np.isclose(val_1, 0)
                and np.isclose(val_2, 0)
                and np.isclose(val_num, 0)
            ):
                continue

            x = k_idx * (Mmax_slice + 1) + m_idx

            x_vals.append(x)
            diff_2.append(val_2 - val_num)



            all_used_positions.add(x)
            all_used_labels[x] = f"({k_idx},{m_idx})"



    plt.plot(
        x_vals,
        diff_2,
        marker="s",
        linestyle="--",
        linewidth=1.5,
        markersize=4,
        label=f"SIM 2 - NUM, t_sim={t_sim_real:.2f}, t_num={t_num_real:.2f}"
    )


plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel(r"$(k,m)$")
plt.ylabel(r"$I_{k,m}^{SIM} - I_{k,m}^{NUM}$")

plt.title(
    rf"Difference in $I_{{k,m}}$ time slices: SIM - NUM "
    rf"$(N={Nv}, \langle k \rangle={Ek})$"
)

used_positions_sorted = sorted(all_used_positions)

plt.xticks(
    used_positions_sorted,
    [all_used_labels[x] for x in used_positions_sorted],
    rotation=90
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()