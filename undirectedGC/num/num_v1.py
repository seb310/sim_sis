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
    "k": 2,
    "k_min": 0,
    "k_max": 20,
    "lmbd": 1.0,
    "rho0inGC": 0.01,
    "t_end": 20.0,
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
rho0inGC = params["rho0inGC"]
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

print('mk=',mk)

from scipy.special import lambertw

print("Expected degree =", mk)

def giant_component_fraction(k):
    return (k + lambertw(-np.exp(-k) * k).real) / k


rho0 = rho0inGC / giant_component_fraction(mk)

#mask_kv_geq_1_i = kv >= 1

#w_i =np.sum(Pk[mask_kv_geq_1_i] * kv[mask_kv_geq_1_i]*(kv[mask_kv_geq_1_i]-1))/mk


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

    #second_sum = np.sum(
    #    -2*P_k_s[mask_k_geq_1_s] * N * m_s[mask_k_geq_1_s] * s_vec[mask_k_geq_1_s]  * w_i * total_i
    #    )
    
    second_sum_old = np.sum(
        -2*P_k_s[mask_k_geq_1_s] * N * m_s[mask_k_geq_1_s] * s_vec[mask_k_geq_1_s] * (k_s[mask_k_geq_1_s]-1) * total_i
        )
    
    third_sum = np.sum(
        P_k_s * N * m_s * s_vec
        )
    
    fourth_sum = np.sum(2*N*P_k_i*m_i*i_vec*kmm_i)

    fifth_sum = -2*N*np.sum(P_k_i[mask_k_geq_1_i]*kmm_i[mask_k_geq_1_i]*(k_i[mask_k_geq_1_i]-1)*i_vec[mask_k_geq_1_i])*total_i


    var_s_dot = np.sum(P_k_s*F*s_vec)-2*np.sum(P_k_s*F*s_vec*(1-s_vec))/N
    var_s_dot_old = first_sum #+ second_sum + third_sum + fourth_sum + fifth_sum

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

# ---------------- Plot s & i ----------------
plt.figure()
plt.plot(t_eval, total_s_t, 'b--')
plt.plot(t_eval, total_i_t, 'r-')
plt.title("SI dynamics")
plt.show()


# ---------------- Plot variance ----------------
plt.figure(figsize=(8,5))

plt.plot(t_eval, var_sol, 'r-', label="dS/dt -2rCov", linewidth=2)

plt.xlabel("Time")
plt.ylabel("Variance")
plt.title("Variance of s(t)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ---------------- Plot variance (together) ----------------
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


# ---------------- Save results ----------------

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


################

times_to_plot = [0.0, 5.0, 10.0]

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
plt.ylabel(r"$P(k)\, s_{k,m}$")

plt.title(r"Weighted $s_{k,m}$ comparison at selected times")

plt.legend()
plt.tight_layout()
plt.show()


# =========================================================
# SAVE ODE OUTPUT (CLEAN FORMAT FOR LATER COMPARISON)
# =========================================================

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



# DEALING WITH THE GC:



print('giant_component_fraction(mk)',giant_component_fraction(mk))
print('total_s_t[-1]:', total_s_t[-1])

print('total_s_t[-1] + giant_component_fraction(mk) = ', total_s_t[-1] + giant_component_fraction(mk))
P0 = Pk[kv == 0][0] if np.any(kv == 0) else 0.0
print("P(0) =", P0)