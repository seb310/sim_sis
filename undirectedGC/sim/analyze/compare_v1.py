# SIMULATIONS

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from avg_over_instances_calculator import aggregate_over_instances

# =========================================================
# PARAMETERS
# =========================================================
sim_ID = "SIsimUNDIRECTED20260520162403"
Nv = "1000"
k = "5"
times_to_plot = [0.0,1.0,2.0]
print(times_to_plot)

curves_dir = Path(
    f"/home/lnf/Desktop/00_sim_SI/{sim_ID}/N{Nv}_k{k}/Curves"
)

# =========================================================
# LOAD AGGREGATED DATA
# =========================================================
res = aggregate_over_instances(
    curves_dir=curves_dir,
    filename_tag=sim_ID,
    tolerance_LCC=0.03
)

# =========================================================
# UNPACK
# =========================================================
t = res["time_grid"]

# fractions
mean_f = res["mean_fractions"]

var_f_total = res["var_fractions"]
var_f_intra = res["var_fractions_intra"]
var_f_inter = res["var_fractions_inter"]

std_f_total = np.sqrt(var_f_total)
std_f_intra = np.sqrt(var_f_intra)
std_f_inter = np.sqrt(var_f_inter)

# skm
mean_skm = res["mean_skm"]

var_skm_total = res["var_skm"]
var_skm_intra = res["var_skm_intra"]
var_skm_inter = res["var_skm_inter"]

std_skm_total = np.sqrt(var_skm_total)

# =========================================================
# TIME WINDOW
# =========================================================
t1 = 0.0
t2 = 10.0

mask = (t >= t1) & (t <= t2)

t = t[mask]

mean_f = mean_f[mask]

var_f_total = var_f_total[mask]
var_f_intra = var_f_intra[mask]
var_f_inter = var_f_inter[mask]

std_f_total = std_f_total[mask]
std_f_intra = std_f_intra[mask]
std_f_inter = std_f_inter[mask]

mean_skm = mean_skm[mask]

var_skm_total = var_skm_total[mask]
var_skm_intra = var_skm_intra[mask]
var_skm_inter = var_skm_inter[mask]

std_skm_total = std_skm_total[mask]

# =========================================================
# BASIC CHECKS
# =========================================================
print("=" * 60)

print("n_instances =", res["n_instances"])
print("mean_LCC =", res["mean_LCC"])
print("var_LCC =", res["var_LCC"])

print("=" * 60)

# S + I = 1 check
sum_states = mean_f[:, 0] + mean_f[:, 1]

print("Max |S + I - 1| =",
      np.max(np.abs(sum_states - 1.0)))

# Var(S) = Var(I) check
var_diff = var_f_total[:, 0] - var_f_total[:, 1]

print("Max |Var(S) - Var(I)| =",
      np.max(np.abs(var_diff)))

print("=" * 60)

# =========================================================
# 1. FRACTIONS ± TOTAL STD
# =========================================================
'''
plt.figure(figsize=(8, 5))

for s in range(mean_f.shape[1]):

    plt.plot(
        t,
        mean_f[:, s],
        label=f"State {s}"
    )

    plt.fill_between(
        t,
        mean_f[:, s] - std_f_total[:, s],
        mean_f[:, s] + std_f_total[:, s],
        alpha=0.2
    )

plt.xlabel("Time")
plt.ylabel("Fraction")
plt.title(f"Fractions ± total std (N={Nv}, k={k})")

plt.legend()
plt.tight_layout()
plt.show()
'''
# =========================================================
# 2. FRACTIONS: INTRA vs INTER VARIANCE
# =========================================================
'''
state_to_plot = 0

plt.figure(figsize=(8, 5))

plt.plot(
    t,
    var_f_intra[:, state_to_plot],
    label="Intra-instance variance"
)

plt.plot(
    t,
    var_f_inter[:, state_to_plot],
    label="Inter-instance variance"
)

plt.plot(
    t,
    var_f_total[:, state_to_plot],
    linestyle="--",
    linewidth=2,
    label="Total variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")

plt.title(
    f"Variance decomposition of state {state_to_plot}"
)

plt.legend()
plt.tight_layout()
plt.show()
'''
# =========================================================
# 3. SKM CURVES (NON-EMPTY ONLY)
# =========================================================
'''
plt.figure(figsize=(10, 6))

Kmax = mean_skm.shape[1]
Mmax = mean_skm.shape[2]

for k_i in range(Kmax):

    for m_i in range(Mmax):

        y = mean_skm[:, k_i, m_i]

        # skip empty curves
        if np.allclose(y, 0):
            continue

        plt.plot(
            t,
            y,
            alpha=0.6,
            label=f"k={k_i}, m={m_i}"
        )

plt.xlabel("Time")
plt.ylabel(r"$S_{k,m}$")

plt.title(
    f"Non-zero $S_{{k,m}}(t)$ curves (N={Nv}, k={k})"
)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.show()

'''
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
'''
plt.figure(figsize=(14, 7))

# keep track of all nonzero x positions
all_used_positions = set()
all_used_labels = {}

for t_target in times_to_plot:

    # closest time index
    idx = np.argmin(np.abs(t - t_target))

    t_real = t[idx]

    S_slice = mean_skm[idx]

    # total S at this time
    total_S = S_slice.sum()

    x_vals = []
    y_vals = []

    Kmax = S_slice.shape[0]
    Mmax = S_slice.shape[1]

    # flatten (k,m) -> single x coordinate
    for k_i in range(Kmax):

        for m_i in range(Mmax):

            val = S_slice[k_i, m_i]

            # skip zeros
            if np.isclose(val, 0):
                continue

            # map (k,m) -> x
            x = k_i * (Mmax + 1) + m_i

            x_vals.append(x)
            y_vals.append(val)

            # store used ticks
            all_used_positions.add(x)
            all_used_labels[x] = f"({k_i},{m_i})"

    plt.plot(
        x_vals,
        y_vals,
        marker='o',
        linewidth=1.5,
        markersize=4,
        label=f"t={t_real:.2f}, total s={total_S:.4f}"
    )
'''
# ---------------------------------------------------------
# ONLY NONZERO TICKS
# ---------------------------------------------------------
'''
tick_positions = sorted(all_used_positions)

tick_labels = [
    all_used_labels[x]
    for x in tick_positions
]

plt.xticks(
    tick_positions,
    tick_labels,
    rotation=90,
    fontsize=8
)

plt.xlabel("(k,m)")
plt.ylabel(r"$s_{k,m}$")

plt.title(
    rf"$s_{{k,m}}$ at selected times"
)

plt.legend()

plt.tight_layout()
plt.show()
'''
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
# ---------------- Plot s & i ----------------
'''
plt.figure()
plt.plot(t_eval, total_s_t, 'b--')
plt.plot(t_eval, total_i_t, 'r-')
plt.title("SI dynamics")
plt.show()
'''

# ---------------- Plot variance ----------------
'''
plt.figure(figsize=(8,5))

plt.plot(t_eval, var_sol, 'r-', label="dS/dt -2rCov", linewidth=2)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("Variance of s(t)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
'''

# ---------------- Plot variance (together) ----------------
'''
plt.figure(figsize=(8,5))

plt.plot(t_eval, var_sol, 'r-', label="current, with dS/dt -2Cov", linewidth=2)
plt.plot(t_eval, var_sol_old, 'b--', label="old, with <k(k-1)>/<k>", linewidth=2)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("Variance of s(t)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

'''
# ---------------- Save results ----------------
'''
output_dir = Path("NumericalResults")
output_dir.mkdir(exist_ok=True)
dt_string = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
csv_path = output_dir / f"num_results_check_{dt_string}_k{Ek}_kmax{k_max}_float{float_bits}.csv"
npz_path = output_dir / f"num_full_solution_check_{dt_string}_k{Ek}_kmax{k_max}_float{float_bits}.npz"

params_to_save = {
    "Ek": Ek,
    "k_min": k_min,
    "k_max": k_max,
    "lmbd": lmbd,
    "rho0": rho0,
    "t_end": t_end,
    "num_t_points": num_t_points
}

df = pd.DataFrame({
    "time": t_eval,
    "total_s": total_s_t,
    "total_i": total_i_t,
    "var_S_t": var_sol
})

with open(csv_path, "w") as f:
    f.write("# Parameters\n")
    for k, v in params_to_save.items():
        f.write(f"# {k}: {v}\n")
    f.write("\n")
    df.to_csv(f, index=False)

np.savez_compressed(
    npz_path,
    t=t_eval,
    s_sol=s_sol,
    i_sol=i_sol,
    var_sol=var_sol,
    **params_to_save
)

print("\nResults saved to:")
print(csv_path)
print(npz_path)


times_to_plot = [0.0, 1.0, 2.0]

km_list = [(k, m) for (k, m) in s_states]
km_to_idx = {km: i for i, km in enumerate(km_list)}

x = np.arange(len(km_list))
labels = [f"{k},{m}" for (k, m) in km_list]

plt.figure(figsize=(14, 6))

for t_target in times_to_plot:

    idx = np.argmin(np.abs(sol.t - t_target))
    t_real = sol.t[idx]

    s_vec = s_sol[:, idx]

    # ----------------------------
    # WEIGHTING APPLIED HERE
    # ----------------------------
    y = np.array([
        P_k_s[km_to_idx[km]] * s_vec[km_to_idx[km]]
        for km in km_list
    ])

    plt.plot(
        x,
        y,
        marker='o',
        linewidth=1.5,
        markersize=4,
        label=f"t={t_real:.2f}"
    )

plt.xticks(x, labels, rotation=90, fontsize=8)

plt.xlabel("(k,m)")
plt.ylabel(r"$P(k) s_{k,m}$")

plt.title(r"Weighted $s_{k,m}$ comparison at selected times")

plt.legend()
plt.tight_layout()
plt.show()

'''
# =========================================================
# SAVE ODE OUTPUT (CLEAN FORMAT FOR LATER COMPARISON)
# =========================================================
'''
output_dir = Path("ODE_output")
output_dir.mkdir(exist_ok=True)

dt_string = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

file_npz = output_dir / f"ode_solution_{dt_string}.npz"

np.savez(
    file_npz,

    # time
    t=sol.t,

    # full state trajectories
    s_sol=s_sol,
    i_sol=i_sol,

    # aggregated observables
    total_s=total_s_t,
    total_i=total_i_t,

    # variance
    var_s=var_sol,
    var_s_old=var_sol_old,

    # structure info (IMPORTANT for matching Skm plots)
    s_states=s_states,
    i_states=i_states,

    k_values=kv,
    Pk=Pk
)

print("\nODE output saved to:")
print(file_npz)


'''
# =========================================================
# MEAN COMPARISON (SIM vs NUM)
# =========================================================

plt.figure(figsize=(9, 5))

# NUM reconstruction
total_s_num = np.sum(s_sol * P_k_s[:, None], axis=0)
total_i_num = np.sum(i_sol * P_k_i[:, None], axis=0)

# SIM means
plt.plot(t, mean_f[:, 0], 'b', label="S (SIM)")
plt.plot(t, mean_f[:, 1], 'r', label="I (SIM)")

# SIM variance bands
plt.fill_between(
    t,
    mean_f[:, 0] - std_f_total[:, 0],
    mean_f[:, 0] + std_f_total[:, 0],
    color='blue',
    alpha=0.2
)

plt.fill_between(
    t,
    mean_f[:, 1] - std_f_total[:, 1],
    mean_f[:, 1] + std_f_total[:, 1],
    color='red',
    alpha=0.2
)

# NUM means
plt.plot(sol.t, total_s_num, 'b--', label="S (NUM)")
plt.plot(sol.t, total_i_num, 'r--', label="I (NUM)")

plt.xlabel("Time")
plt.ylabel("Fraction")
plt.title("Mean dynamics: SIM vs NUM (with SIM variance)")
plt.legend()
plt.tight_layout()
plt.show()


# =========================================================
# skm COMPARISON (SIM vs NUM)
# =========================================================
'''

# ---------------------------------------------------------
# Canonical state list (NUM reference)
# ---------------------------------------------------------
km_list = [tuple(x) for x in s_states]
x = np.arange(len(km_list))
labels = [f"{k},{m}" for (k, m) in km_list]

# ---------------------------------------------------------
# Helper: build NUM dictionary at a given time index
# ---------------------------------------------------------
def build_num_dict(idx_num):
    return {
        tuple(s_states[i]): s_sol[i, idx_num]
        for i in range(len(s_states))
    }

# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------
fig, axes = plt.subplots(1, len(times_to_plot), figsize=(18, 5), sharey=True)

for ax, t_target in zip(axes, times_to_plot):

    # -------------------------
    # time indices
    # -------------------------
    idx_sim = np.argmin(np.abs(t - t_target))
    idx_num = np.argmin(np.abs(sol.t - t_target))

    # -------------------------
    # NUM dict (correct ordering)
    # -------------------------
    num_dict = build_num_dict(idx_num)

    # -------------------------
    # SIM slice
    # -------------------------
    sim_slice = mean_skm[idx_sim]

    # detect format safely
    sim_dict = {}

    if sim_slice.ndim == 2:
        # (k,m) matrix format
        for k_i in range(sim_slice.shape[0]):
            for m_i in range(sim_slice.shape[1]):
                sim_dict[(k_i, m_i)] = sim_slice[k_i, m_i]
    else:
        # flat vector assumed aligned to s_states
        for i, km in enumerate(km_list):
            if i < len(sim_slice):
                sim_dict[km] = sim_slice[i]

    # -----------------------------------------------------
    # build aligned vectors
    # -----------------------------------------------------
    y_sim = np.array([sim_dict.get(km, 0.0) for km in km_list])
    y_num = np.array([num_dict.get(km, 0.0) for km in km_list])

    # weighting (same as SIM plots)
    y_num_w = P_k_s * y_num

    # -----------------------------------------------------
    # plot
    # -----------------------------------------------------
    ax.plot(x, y_sim, 'o-', label="SIM", linewidth=1.2, markersize=3)
    ax.plot(x, y_num_w, 's--', label="NUM", linewidth=1.2, markersize=3)

    ax.set_title(f"t ≈ {t_target}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_xlabel("(k,m)")

# ---------------------------------------------------------
axes[0].set_ylabel(r"$P(k) s_{k,m}$")
axes[-1].legend()

plt.suptitle("SKM comparison: SIM vs NUM (corrected mapping)", y=1.02)
plt.tight_layout()
plt.savefig("skm_time_slices.svg", format="svg")
plt.show()

'''
### variance attempt
'''
v_pt_1 = total_s_t*(1-total_s_t)/N


L = N * np.sum(kv * Pk)/2.0

v_pt_2 = 2*L*(np.sum(P_k_s * (k_s - m_s) * s_vec) - total_s_t**2)/N**2/N

plt.figure(figsize=(8,5))

plt.plot(
    t_eval,
    v_pt_1,
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.plot(
    t_eval,
    v_pt_2,
    linewidth=2,
    label=r"rest"
)

plt.plot(
    t_eval,
    v_pt_2+v_pt_1,
    linewidth=2,
    label=r"total"
)


plt.xlabel("Time")
plt.ylabel("Variance")

plt.title("self")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "variance_point_theory.svg",
    format="svg",
    bbox_inches="tight"
)

plt.show()


'''
##############


# =========================================================
# COMPARE s(1-s)/N WITH INTER-INSTANCE VARIANCE
# =========================================================

# ---------------------------------------------------------
# SIMULATION inter-instance variance of S
# ---------------------------------------------------------
intervar_sim = var_f_inter[:, 0]
'''
# ---------------------------------------------------------
# NUMERICAL point-like contribution
# s(1-s)/N
# ---------------------------------------------------------
s_num = total_s_t

v_point = s_num * (1.0 - s_num) / N

v_door = v_point + 2*L*(np.sum(P_k_s * (k_s - m_s) * s_vec) - total_s_t**2)/N**2/N

# ---------------------------------------------------------
# PLOT
# ---------------------------------------------------------
plt.figure(figsize=(8, 5))

# simulation inter variance
plt.plot(
    t,
    intervar_sim,
    linewidth=2,
    label="Simulation inter-instance variance"
)

# numerical s(1-s)/N
plt.plot(
    t_eval,
    v_point,
    "--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

# door expression
plt.plot(
    t_eval,
    v_door,
    "--",
    linewidth=2,
    label=r"Door expression (point + rest)"
)

plt.xlabel("Time")
plt.ylabel("Variance")

plt.title(
    r"Comparison: inter-instance variance vs $s(1-s)/N$"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "intervar_vs_s1ms_over_N.svg",
    format="svg",
    bbox_inches="tight"
)

plt.show()
'''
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

print("max difference =",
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

var_test = N*total_s_t  + Ekk_psi2_k_t.sum(axis=0) - Ekk_phi2_k_t.sum(axis=0) + offdiag_sum_t


# =========================================================
# Compare var_test with binomial baseline and intra variance
# =========================================================

# binomial variance baseline
binomial_t = total_s_t * (1.0 - total_s_t) / N

# simulation intra-instance variance of S
intra_sim_t = var_f_intra[:, 0]

# If var_test is built from counts / edge counts, put it on fraction-variance scale
var_test_scaled = var_test / N**2

plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    var_test_scaled,
    linewidth=2,
    label=r"var_test / $N^2$"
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
    intervar_sim,
    ":",
    linewidth=2,
    label="Simulation inter variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test vs binomial baseline vs intra variance")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# var_test = N*total_s_t  + Ekk_psi2_k_t.sum(axis=0) - Ekk_phi2_k_t.sum(axis=0) + offdiag_sum_t

#Ekk_psi2_k_t_off_sum
#Ekk_phi2_k_t_off_sum

plt.figure(figsize=(8, 5))

plt.plot(
    sol.t,
    total_s_t / N,
    linewidth=2,
    label=r"$N$ total_s_t / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_psi2_k_t.sum(axis=0)/ N**2,
    linewidth=2,
    label=r"Ekk_psi2_k_t.sum(axis=0) / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_phi2_k_t.sum(axis=0)/ N**2,
    linewidth=2,
    label=r"Ekk_phi2_k_t.sum(axis=0) / $N**2$"
)

plt.plot(
    sol.t,
    Ekk_psi2_k_t_off_sum/ N**2,
    linewidth=2,
    label=r"Ekk_psi2_k_t_off_sum / $N**2$"
)


plt.plot(
    sol.t,
    Ekk_phi2_k_t_off_sum/ N**2,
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

var_test_2 = (N * total_s_t + offdiag_sum_t_v2 + diag_sum_t_v2)/N**2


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
    intervar_sim,
    ":",
    linewidth=2,
    label="Simulation inter variance"
)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("var_test vs binomial baseline vs intra variance")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
