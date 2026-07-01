import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from calculator import *

# ============================================================
# paths & settings
# ============================================================

beta = 1.0

base_dir_1 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260525165927/N1000_k5"

curves_dir_1 = Path(f"{base_dir_1}/Curves")
graphs_dir_1 = Path(f"{base_dir_1}/Graphs")

instance_number_1 = 0
N_processes_1 = 10000

filename_tag_1 = "SIsimUNDIRECTED20260525165927"

# this is the global cutoff used in simulation
Kmax = 20

t_max_1 = 4

# ====================================================================
# some loading
# ====================================================================

files_graphs_1 = sorted(graphs_dir_1.glob("graph*.npz"))

files_graphs_1 = [f for f in files_graphs_1 if filename_tag_1 in f.name]

f = files_graphs_1[instance_number_1]
d = np.load(f)

N_vertices_in_GC_1 = int(d["N_vertices_in_LCC"])
v1_1 = np.asarray(d["v1_sorted"], dtype=np.int32)
v2_1 = np.asarray(d["v2_sorted_by_v1"], dtype=np.int32)

# IMPORTANT:
# this makes Ekk[k, kprime] use the actual degree values as indices
k_values_1 = np.arange(Kmax + 1, dtype=np.int32)

deg_1 = np.zeros(N_vertices_in_GC_1, dtype=np.int32)

np.add.at(deg_1, v1_1, 1)
np.add.at(deg_1, v2_1, 1)

# ====================================================================
# degree distribution from the actual graph P(k)
# ====================================================================

n_k_1 = np.bincount(deg_1.astype(int), minlength=Kmax + 1) # n_k is here!!!
Pk_1 = n_k_1 / N_vertices_in_GC_1
populated_degrees = Pk_1 > 0

Pk_normalization_check_1 = np.sum(Pk_1)
print(f"sum_k P(k) = {Pk_normalization_check_1}")

# ============================================================
# calculate Ekk - it is upper triangular, mind that!
# ============================================================

k_to_idx_1 = {int(k): i for i, k in enumerate(k_values_1)}

Ekk_1 = np.zeros((len(k_values_1), len(k_values_1)), dtype=np.float64)

d1_1 = deg_1[v1_1]
d2_1 = deg_1[v2_1]

for a, b in zip(d1_1, d2_1):
    a = int(a)
    b = int(b)

    if a not in k_to_idx_1 or b not in k_to_idx_1:
        continue

    # force upper triangular storage
    k_low = min(a, b)
    k_high = max(a, b)

    ia = k_to_idx_1[k_low]
    ib = k_to_idx_1[k_high]

    Ekk_1[ia, ib] += 1.0

# ============================================================
# sepparate Ekk to diagonal and offdiagonal - the offdiagonal is symetrised to count every edge twice!
# ============================================================

Ekk_diag_1 = np.diag(Ekk_1)

Ekk_offdiag_1 = Ekk_1 + Ekk_1.T - 2*np.diag(np.diag(Ekk_1))

# ============================================================
# some graph & Ekk info printing
# ============================================================

total_edges_1 = Ekk_1.sum()
total_wedges_1 = np.sum(n_k_1 * (k_values_1 * (k_values_1 - 1) / 2.0))

#print("Ekk shape:", Ekk_1.shape)
print("k_values:", k_values_1)
print("max degree in graph:", deg_1.max())
print("total Ekk count:", total_edges_1)
print("total wedge count:", total_wedges_1 )


#=============================================================
#
# triangle counting
#
#=============================================================

def count_triangles_edge_list(N_vertices, v1, v2):
    neigh = [set() for _ in range(N_vertices)]

    for a, b in zip(v1, v2):
        a = int(a)
        b = int(b)

        if a == b:
            continue

        neigh[a].add(b)
        neigh[b].add(a)

    triangles = 0

    # count only ordered triples u < v < w
    for u in range(N_vertices):
        Nu_greater = [v for v in neigh[u] if v > u]

        for v in Nu_greater:
            triangles += sum(
                1 for w in Nu_greater
                if w > v and w in neigh[v]
            )

    return triangles

triangles_1 = count_triangles_edge_list(
    N_vertices_in_GC_1,
    v1_1,
    v2_1
)

print("number of triangles in graph 1:", triangles_1)
print("total_wedges in graph 1:", total_wedges_1)
print("triangles/total_wedges in graph 1:", triangles_1/total_wedges_1)

# ============================================================
# loading s_{k,m} and i_{k,m}
# ============================================================

files_curves_1 = sorted(curves_dir_1.glob("curves_instanceNo*.npz"))

files_curves_1 = [f for f in files_curves_1 if filename_tag_1 in f.name]

matches = []

for f in files_curves_1:
    d = np.load(f)

    inst = int(d["instance_number"])
    nproc = int(d["N_processes"])

    if inst == instance_number_1 and nproc == N_processes_1:
        matches.append(f)

if len(matches) == 0:
    raise RuntimeError(
        f"No file found for instance_number={instance_number_1}, "
        f"N_processes={N_processes_1}, filename_tag='{filename_tag_1}'"
    )

if len(matches) > 1:
    print("Warning: multiple matching files found. Using the first one:")
    for f in matches:
        print("   ", f)

f = matches[0]
d = np.load(f)

# -------------------------------
# robust key reader
# handles both var_s_1km and var_Skm style names
# -------------------------------
def get_key(*possible_keys):
    for key in possible_keys:
        if key in d.files:
            return d[key]
    raise KeyError(f"None of these keys found: {possible_keys}")

time_grid_1 = d["time_grid"]
plot_mask_1 = time_grid_1 <= t_max_1

mean_fractions_1 = d["mean_fractions"]
var_fractions_1 = d["var_fractions"]

mean_skm_1 = d["mean_skm"]
mean_ikm_1 = d["mean_ikm"]

var_s_1km_1 = get_key("var_skm", "var_Skm")
var_i_1km_1 = get_key("var_ikm", "var_Ikm")

# -------------------------------
# extract s(t), i(t)
# assumes SI model:
# state 0 = S
# state 1 = I
# -------------------------------
s = mean_fractions_1[:, 0]
i = mean_fractions_1[:, 1]

var_s_1 = var_fractions_1[:, 0]
var_i_1 = var_fractions_1[:, 1]

# ============================================================
# normalize m-resolved s_{k,m} and i_{k,m} by P(k) first
# then calculate normalized s_k and i_k
# ============================================================

# mean_skm_1 shape:
# time x k x m
#
# Pk_1 shape:
# k

phi_s_k_m_1 = np.zeros_like(mean_skm_1, dtype=float)
phi_i_k_m_1 = np.zeros_like(mean_ikm_1, dtype=float)

T_1, K_1, M_1 = phi_s_k_m_1.shape

np.divide(
    mean_skm_1,
    Pk_1[None, :, None],
    out=phi_s_k_m_1,
    where=(Pk_1[None, :, None] > 0)
)

np.divide(
    mean_ikm_1,
    Pk_1[None, :, None],
    out=phi_i_k_m_1,
    where=(Pk_1[None, :, None] > 0)
)

# now sum over m
phi_s_k_1 = np.sum(phi_s_k_m_1, axis=2)
phi_i_k_1 = np.sum(phi_i_k_m_1, axis=2)

#print("phi_s_k_m_1 shape:", phi_s_k_m_1.shape)
#print("phi_i_k_m_1 shape:", phi_i_k_m_1.shape)

#print("phi_s_k_1 shape:", phi_s_k_1.shape)
#print("phi_i_k_1 shape:", phi_i_k_1.shape)

print(
    "max abs phi_s_k_1 + phi_i_k_1 - 1:",
    np.max(np.abs(phi_s_k_1[:, populated_degrees] + phi_i_k_1[:, populated_degrees] - 1.0))
)

# ============================================================
# binomial (by k) part of the variance
# ============================================================

static_var_binom_resolved_by_k = np.sum(n_k_1[None, :]*phi_s_k_1*(1-phi_s_k_1), axis = 1)/(N_vertices_in_GC_1**2)

# ============================================================
# plot binomial variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_binom_resolved_by_k[plot_mask_1],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"binomial variance")
# plt.title("Binomial variance resolved by degree")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# comparison plot: binomial variance vs simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_binom_resolved_by_k[plot_mask_1],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$",
#     linewidth=2
# )


# plt.plot(
#     time_grid_1[plot_mask_1],
#     var_s_1[plot_mask_1],
#     label=r"simulation variance of $s(t)$",
#     linestyle="--",
#     linewidth=2
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Simulation variance vs degree-resolved binomial variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# sum_{m} m phi_s_k_m,     sum_m m phi_i_s_k_m
# sum_{m} (k-m) phi_s_k_m, sum_m (k-m) phi_i_s_k_m
# ============================================================

m_vals_1 = np.arange(M_1)
k_vals_1 = np.arange(K_1)

m_grid_1 = m_vals_1[None, None, :]
mbar_grid_1 = k_vals_1[None, :, None] - m_grid_1

m_phi_s_k_1 = np.sum(m_grid_1 * phi_s_k_m_1, axis=2)
m_phi_i_k_1 = np.sum(m_grid_1 * phi_i_k_m_1, axis=2)

mbar_phi_s_k_1 = np.sum(mbar_grid_1 * phi_s_k_m_1, axis=2)
mbar_phi_i_k_1 = np.sum(mbar_grid_1 * phi_i_k_m_1, axis=2)

#print("m_phi_s_k_1 shape:", m_phi_s_k_1.shape)
#print("m_phi_i_k_1 shape:", m_phi_i_k_1.shape)
#print("mbar_phi_s_k_1 shape:", mbar_phi_s_k_1.shape)
#print("mbar_phi_i_k_1 shape:", mbar_phi_i_k_1.shape)

##############################################################
##############################################################
# E_{k1,k2}*phi_s_k1*phi_s_k2 parts that do not depend on the closure
##############################################################
##############################################################

# ============================================================
# sum_k E_{k,k} phi_s_k^2
# ============================================================

sum_Ekk_diag_phi_s_k_squared_1 = np.sum(
    Ekk_diag_1[None, :] * phi_s_k_1**2,
    axis=1
)

#print("sum_Ekk_diag_phi_s_squared_1 shape:", sum_Ekk_diag_phi_s_k_squared_1.shape)

# ============================================================
# sum_{k1} sum_{k2 != k1} E_{k1,k2} phi_s_k1 phi_s_k2
# ============================================================

phi_s_k1_times_phi_s_k2_1 = (
    phi_s_k_1[:, :, None]
    * phi_s_k_1[:, None, :]
)

sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1 = np.sum(
    Ekk_offdiag_1[None, :, :]
    * phi_s_k1_times_phi_s_k2_1,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1 shape:", sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1.shape)


sum_Ekk_full_phi_s_k1_times_phi_s_k2_1 = sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1 + sum_Ekk_diag_phi_s_k_squared_1


##############################################################
##############################################################
###################### "cavity" closure ######################
##############################################################
##############################################################

# ============================================================
# cavity_phi_s_k_1 = sum_{m=0}^{k-1} phi_s_{k,m}
# computed as full sum minus the m=k term
# ============================================================

phi_s_k_k_1 = np.zeros_like(phi_s_k_1) # its just the same shape as there is one per k

for k in range(K_1):
    phi_s_k_k_1[:, k] = phi_s_k_m_1[:, k, k]

cavity_phi_s_k_1 = phi_s_k_1 - phi_s_k_k_1

#print("cavity_phi_s_k_1 shape:", cavity_phi_s_k_1.shape)

# ============================================================
# cavity_theta_SS_{k1,k2}
#
# cavity_theta_SS_{k1,k2}(t)
# = cavity_phi_s_k1(t)
#   * mbar_phi_s_k2(t) / (mbar_phi_s_k2(t) + mbar_phi_i_k2(t))
# ============================================================

cavity_denom_mbar_k_1 = mbar_phi_s_k_1 + mbar_phi_i_k_1

cavity_frac_mbar_s_k_1 = np.zeros_like(mbar_phi_s_k_1, dtype=float)

np.divide(
    mbar_phi_s_k_1,
    cavity_denom_mbar_k_1,
    out=cavity_frac_mbar_s_k_1,
    where=(cavity_denom_mbar_k_1 > 0)
)

theta_SS_cavity_k1_k2_1 = (
    cavity_phi_s_k_1[:, :, None]
    * cavity_frac_mbar_s_k_1[:, None, :]
)

#print("frac_mbar_s_k_1 shape:", cavity_frac_mbar_s_k_1.shape)
#print("theta_SS_cavity_k1_k2_1 shape:", theta_SS_cavity_k1_k2_1.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_theta_SS_{k,k}
# ============================================================

theta_SS_cavity_k1_k1_1 = np.diagonal(
    theta_SS_cavity_k1_k2_1,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_cavity_1 = np.sum(
    Ekk_diag_1[None, :] * theta_SS_cavity_k1_k1_1,
    axis=1
)

#print("theta_SS_cavity_k1_k1_1 shape:", theta_SS_cavity_k1_k1_1.shape)
#print("sum_Ekk_diag_theta_SS_cavity_1 shape:", sum_Ekk_theta_SS_diag_cavity_1.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_1
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_cavity_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_cavity_1 = np.sum(
    Ekk_offdiag_1[None, :, :] * theta_SS_cavity_k1_k2_1,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_cavity_1 shape:", sum_Ekk_theta_SS_offdiag_cavity_1.shape)



# ============================================================
# cavity plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_diag_cavity_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_offdiag_cavity_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\theta^{\mathrm{cav}}_{k_1,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_diag_phi_s_k_squared_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\varphi_{s,k_1}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}$")
# plt.title(r"Different cavity contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_cavity
# ============================================================

static_var_diag_cavity_1 = (sum_Ekk_theta_SS_diag_cavity_1 - sum_Ekk_diag_phi_s_k_squared_1) / (N_vertices_in_GC_1**2)

#print("static_var_diag_cavity_1 shape:", static_var_diag_cavity_1.shape)

# ============================================================
# plot var_diag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_diag_cavity_1[plot_mask_1],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag cavity variance contribution")
# plt.title(r"Diagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_cavity
# ============================================================

static_var_offdiag_cavity_1 = (sum_Ekk_theta_SS_offdiag_cavity_1 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1) / (N_vertices_in_GC_1**2)

#print("static_var_offdiag_cavity_1 shape:", static_var_offdiag_cavity_1.shape)

# ============================================================
# plot static_var_offdiag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_offdiag_cavity_1[plot_mask_1],
#     linewidth=2,
#     label=r"$\left(\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\theta^{\mathrm{cav}}_{k_1,k_2} - \sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\varphi_{s,k_1}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag cavity variance contribution")
# plt.title(r"Offdiagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag cavity variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_diag_cavity_1[plot_mask_1],
#     linewidth=2,
#     label=r"diag cavity"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_offdiag_cavity_1[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static cavity variance contribution")
# plt.title(r"Static cavity variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_cavity
# ============================================================

static_var_full_cavity = static_var_binom_resolved_by_k + static_var_diag_cavity_1 + static_var_offdiag_cavity_1


# ============================================================
# plot static_var_full_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_cavity[plot_mask_1],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# plot static_var_full_cavity vs var_s_1
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_cavity[plot_mask_1],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     var_s_1[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
######################### closure b ##########################
##############################################################
##############################################################

# ============================================================
# closure b theta_SS_{k1,k2}
#
# theta_SS_b_{k1,k2}
# =
# mbar_phi_s_k1 * mbar_phi_s_k2
# /
# (
#   mbar_phi_s_k1 * mbar_phi_s_k2
# + mbar_phi_i_k1 * m_phi_s_k2
# + m_phi_s_k1    * mbar_phi_i_k2
# + m_phi_i_k1    * m_phi_i_k2
# )
# ============================================================

num_theta_SS_b_1 = (
    mbar_phi_s_k_1[:, :, None]
    * mbar_phi_s_k_1[:, None, :]
)

denom_theta_SS_b_1 = (
    mbar_phi_s_k_1[:, :, None] * mbar_phi_s_k_1[:, None, :]
    + mbar_phi_i_k_1[:, :, None] * m_phi_s_k_1[:, None, :]
    + m_phi_s_k_1[:, :, None]    * mbar_phi_i_k_1[:, None, :]
    + m_phi_i_k_1[:, :, None]    * m_phi_i_k_1[:, None, :]
)

theta_SS_closure_B_k1_k2_1 = np.zeros_like(num_theta_SS_b_1, dtype=float)

np.divide(
    num_theta_SS_b_1,
    denom_theta_SS_b_1,
    out=theta_SS_closure_B_k1_k2_1,
    where=(denom_theta_SS_b_1 > 0)
)

#print("theta_SS_closure_B_k1_k2_1 shape:", theta_SS_closure_B_k1_k2_1.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_closure_B{k,k}
# ============================================================

theta_SS_closure_B_k1_k1_1 = np.diagonal(
    theta_SS_closure_B_k1_k2_1,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_closure_B_1 = np.sum(
    Ekk_diag_1[None, :] * theta_SS_closure_B_k1_k1_1,
    axis=1
)

#print("theta_SS_closure_B_k1_k1_1 shape:", theta_SS_closure_B_k1_k1_1.shape)
#print("sum_Ekk_diag_theta_SS_closure_B_1 shape:", sum_Ekk_theta_SS_diag_closure_B_1.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_1
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_closure_B_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_closure_B_1 = np.sum(
    Ekk_offdiag_1[None, :, :] * theta_SS_closure_B_k1_k2_1,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_closure_B_1 shape:", sum_Ekk_theta_SS_offdiag_closure_B_1.shape)

# ============================================================
# closure b plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_diag_closure_B_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_offdiag_closure_B_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\theta^{\mathrm{B}}_{k_1,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_diag_phi_s_k_squared_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\varphi_{s,k_1}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}$")
# plt.title(r"Different closure b contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_closure_B
# ============================================================

static_var_diag_closure_B_1 = (sum_Ekk_theta_SS_diag_closure_B_1 - sum_Ekk_diag_phi_s_k_squared_1) / (N_vertices_in_GC_1**2)

#print("static_var_diag_closure_B_1 shape:", static_var_diag_closure_B_1.shape)

# ============================================================
# plot var_diag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_diag_closure_B_1[plot_mask_1],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag closure B variance contribution")
# plt.title(r"Diagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_closure_B
# ============================================================

static_var_offdiag_closure_B_1 = (sum_Ekk_theta_SS_offdiag_closure_B_1 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_1) / (N_vertices_in_GC_1**2)

#print("static_var_offdiag_closure_B_1 shape:", static_var_offdiag_closure_B_1.shape)

# ============================================================
# plot static_var_offdiag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_offdiag_closure_B_1[plot_mask_1],
#     linewidth=2,
#     label=r"$\left(\sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\theta^{\mathrm{B}}_{k_1,k_2} - \sum_{k_1}\sum_{k_2\neq k_1} E_{k_1,k_2}\varphi_{s,k_1}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag closure B variance contribution")
# plt.title(r"Offdiagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag closure B variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_diag_closure_B_1[plot_mask_1],
#     linewidth=2,
#     label=r"diag closure B"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_offdiag_closure_B_1[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static closure B variance contribution")
# plt.title(r"Static closure B variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_closure_B
# ============================================================

static_var_full_closure_B = static_var_binom_resolved_by_k + static_var_diag_closure_B_1 + static_var_offdiag_closure_B_1

# ============================================================
# plot static_var_full_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_closure_B[plot_mask_1],
#     linewidth=2,
#     label=r"binomial + diag closure B + offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static closure B variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot both full closure variances and the simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_cavity[plot_mask_1],
#     linewidth=2,
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_closure_B[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     var_s_1[plot_mask_1],
#     linewidth=2,
#     linestyle=":",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full closure variances vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
################### straight edge counting ###################
##############################################################
##############################################################

# ============================================================
# sum_k n_k sum_m m phi_s_{k,m}
# ============================================================

# ============================================================
# SS_1 = 1/2 sum_k n_k sum_m (k-m) phi_s_{k,m}
# once-counted number of SS edges
# ============================================================

SS_1 = 0.5 * np.sum(
    n_k_1[None, :] * mbar_phi_s_k_1,
    axis=1
)

# ============================================================
# SI_1 = sum_k n_k sum_m m phi_s_{k,m}
# once-counted number of SI edges
# ============================================================

SI_1 = np.sum(
    n_k_1[None, :] * m_phi_s_k_1,
    axis=1
)

# optional consistency check:
# same SI count from infected side:
# sum_k n_k sum_m (k-m) phi_i_{k,m}
SI_1_from_I = np.sum(
    n_k_1[None, :] * mbar_phi_i_k_1,
    axis=1
)

print(
    "max abs SI_1 - SI_1_from_I:",
    np.max(np.abs(SI_1 - SI_1_from_I))
)

# ============================================================
# II_1 = 1/2 sum_k n_k sum_m m phi_i_{k,m}
# once-counted number of II edges
# ============================================================

II_1 = 0.5 * np.sum(
    n_k_1[None, :] * m_phi_i_k_1,
    axis=1
)

# ============================================================
# optional total-edge consistency check
# SS + SI + II should equal total_edges_1
# ============================================================

total_edges_from_states_1 = SS_1 + SI_1 + II_1

print(
    "max abs SS_1 + SI_1 + II_1 - total_edges_1:",
    np.max(np.abs(total_edges_from_states_1 - total_edges_1))
)

print("SS_1 shape:", SS_1.shape)
print("SI_1 shape:", SI_1.shape)
print("II_1 shape:", II_1.shape)

# ============================================================
# compare straight edge counting to closure B theta edge count
# ============================================================

# sum_Ekk_theta_SS_total_cavity_1 = (
#     sum_Ekk_theta_SS_diag_cavity_1
#     + sum_Ekk_theta_SS_offdiag_cavity_1
# )

# sum_Ekk_theta_SS_total_closure_B_1 = (
#     sum_Ekk_theta_SS_diag_closure_B_1
#     + sum_Ekk_theta_SS_offdiag_closure_B_1
# )

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_n_k_mbar_phi_s_k_m_1[plot_mask_1],
#     linewidth=2,
#     label=r"$\sum_k n_k \sum_m (k-m)\varphi_{s,k,m}$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_total_cavity_1[plot_mask_1],
#     linewidth=2,
#     linestyle=":",
#     label=r"$\sum E\theta^{\mathrm{cav}}$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     sum_Ekk_theta_SS_total_closure_B_1[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"$\sum E\theta^{\mathrm{B}}$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"edge count")
# plt.title(r"Straight edge count vs closure edge counts")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

##############################################################
##############################################################
############# straight edge counting as a closure ############
##############################################################
##############################################################

static_var_s_1um_n_k_mbar_phi_s_k_m_1 = static_var_binom_resolved_by_k + (SS_1-sum_Ekk_full_phi_s_k1_times_phi_s_k2_1)/(N_vertices_in_GC_1**2)

# ============================================================
# plot straight edge-counting full variance vs other full variances
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_s_1um_n_k_mbar_phi_s_k_m_1[plot_mask_1],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_cavity[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_closure_B[plot_mask_1],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Non-simulation full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot straight edge-counting full variance vs other full variances + simulation
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_s_1um_n_k_mbar_phi_s_k_m_1[plot_mask_1],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_cavity[plot_mask_1],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     static_var_full_closure_B[plot_mask_1],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     var_s_1[plot_mask_1],
#     linewidth=2,
#     linestyle="-.",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()



##########################################################################
################################## SIM 2 #################################
##########################################################################


# ============================================================
# paths & settings
# ============================================================

base_dir_2 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260527180942/N10000_k5"

curves_dir_2 = Path(f"{base_dir_2}/Curves")
graphs_dir_2 = Path(f"{base_dir_2}/Graphs")

instance_number_2 = 0
N_processes_2 = 10000

filename_tag_2 = "SIsimUNDIRECTED20260527180942"

# this is the global cutoff used in simulation
Kmax = 20

t_max_2 = 4

# ====================================================================
# some loading
# ====================================================================

files_graphs_2 = sorted(graphs_dir_2.glob("graph*.npz"))

files_graphs_2 = [f for f in files_graphs_2 if filename_tag_2 in f.name]

f = files_graphs_2[instance_number_2]
d = np.load(f)

N_vertices_in_GC_2 = int(d["N_vertices_in_LCC"])
v1_2 = np.asarray(d["v1_sorted"], dtype=np.int32)
v2_2 = np.asarray(d["v2_sorted_by_v1"], dtype=np.int32)

# IMPORTANT:
# this makes Ekk[k, kprime] use the actual degree values as indices
k_values_2 = np.arange(Kmax + 1, dtype=np.int32)

deg_2 = np.zeros(N_vertices_in_GC_2, dtype=np.int32)

np.add.at(deg_2, v1_2, 1)
np.add.at(deg_2, v2_2, 1)

# ====================================================================
# degree distribution from the actual graph P(k)
# ====================================================================

n_k_2 = np.bincount(deg_2.astype(int), minlength=Kmax + 1) # n_k is here!!!
Pk_2 = n_k_2 / N_vertices_in_GC_2
populated_degrees = Pk_2 > 0

Pk_normalization_check_2 = np.sum(Pk_2)
print(f"sum_k P(k) = {Pk_normalization_check_2}")

# ============================================================
# calculate Ekk - it is upper triangular, mind that!
# ============================================================

k_to_idx_2 = {int(k): i for i, k in enumerate(k_values_2)}

Ekk_2 = np.zeros((len(k_values_2), len(k_values_2)), dtype=np.float64)

d1_2 = deg_2[v1_2]
d2_2 = deg_2[v2_2]

for a, b in zip(d1_2, d2_2):
    a = int(a)
    b = int(b)

    if a not in k_to_idx_2 or b not in k_to_idx_2:
        continue

    # force upper triangular storage
    k_low = min(a, b)
    k_high = max(a, b)

    ia = k_to_idx_2[k_low]
    ib = k_to_idx_2[k_high]

    Ekk_2[ia, ib] += 1.0

# ============================================================
# sepparate Ekk to diagonal and offdiagonal - the offdiagonal is symetrised to count every edge twice!
# ============================================================

Ekk_diag_2 = np.diag(Ekk_2)

Ekk_offdiag_2 = Ekk_2 + Ekk_2.T - 2*np.diag(np.diag(Ekk_2))

# ============================================================
# some graph & Ekk info printing
# ============================================================

#print("Ekk shape:", Ekk_2.shape)
print("k_values:", k_values_2)
print("max degree in graph:", deg_2.max())
print("total Ekk count:", Ekk_2.sum())

# ============================================================
# loading s_{k,m} and i_{k,m}
# ============================================================

files_curves_2 = sorted(curves_dir_2.glob("curves_instanceNo*.npz"))

files_curves_2 = [f for f in files_curves_2 if filename_tag_2 in f.name]

matches = []

for f in files_curves_2:
    d = np.load(f)

    inst = int(d["instance_number"])
    nproc = int(d["N_processes"])

    if inst == instance_number_2 and nproc == N_processes_2:
        matches.append(f)

if len(matches) == 0:
    raise RuntimeError(
        f"No file found for instance_number={instance_number_2}, "
        f"N_processes={N_processes_2}, filename_tag='{filename_tag_2}'"
    )

if len(matches) > 1:
    print("Warning: multiple matching files found. Using the first one:")
    for f in matches:
        print("   ", f)

f = matches[0]
d = np.load(f)

# -------------------------------
# robust key reader
# handles both var_s_2km and var_Skm style names
# -------------------------------
def get_key(*possible_keys):
    for key in possible_keys:
        if key in d.files:
            return d[key]
    raise KeyError(f"None of these keys found: {possible_keys}")

time_grid_2 = d["time_grid"]
plot_mask_2 = time_grid_2 <= t_max_2

mean_fractions_2 = d["mean_fractions"]
var_fractions_2 = d["var_fractions"]

mean_skm_2 = d["mean_skm"]
mean_ikm_2 = d["mean_ikm"]

var_s_2km_2 = get_key("var_skm", "var_Skm")
var_i_2km_2 = get_key("var_ikm", "var_Ikm")

# -------------------------------
# extract s(t), i(t)
# assumes SI model:
# state 0 = S
# state 1 = I
# -------------------------------
s = mean_fractions_2[:, 0]
i = mean_fractions_2[:, 1]

var_s_2 = var_fractions_2[:, 0]
var_i_2 = var_fractions_2[:, 1]

# ============================================================
# normalize m-resolved s_{k,m} and i_{k,m} by P(k) first
# then calculate normalized s_k and i_k
# ============================================================

# mean_skm_2 shape:
# time x k x m
#
# Pk_2 shape:
# k

phi_s_k_m_2 = np.zeros_like(mean_skm_2, dtype=float)
phi_i_k_m_2 = np.zeros_like(mean_ikm_2, dtype=float)

T_2, K_2, M_2 = phi_s_k_m_2.shape

np.divide(
    mean_skm_2,
    Pk_2[None, :, None],
    out=phi_s_k_m_2,
    where=(Pk_2[None, :, None] > 0)
)

np.divide(
    mean_ikm_2,
    Pk_2[None, :, None],
    out=phi_i_k_m_2,
    where=(Pk_2[None, :, None] > 0)
)

# now sum over m
phi_s_k_2 = np.sum(phi_s_k_m_2, axis=2)
phi_i_k_2 = np.sum(phi_i_k_m_2, axis=2)

#print("phi_s_k_m_2 shape:", phi_s_k_m_2.shape)
#print("phi_i_k_m_2 shape:", phi_i_k_m_2.shape)

#print("phi_s_k_2 shape:", phi_s_k_2.shape)
#print("phi_i_k_2 shape:", phi_i_k_2.shape)

print(
    "max abs phi_s_k_2 + phi_i_k_2 - 1:",
    np.max(np.abs(phi_s_k_2[:, populated_degrees] + phi_i_k_2[:, populated_degrees] - 1.0))
)

# ============================================================
# binomial (by k) part of the variance
# ============================================================

static_var_binom_resolved_by_k = np.sum(n_k_2[None, :]*phi_s_k_2*(1-phi_s_k_2), axis = 1)/(N_vertices_in_GC_2**2)

# ============================================================
# plot binomial variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_binom_resolved_by_k[plot_mask_2],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"binomial variance")
# plt.title("Binomial variance resolved by degree")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# comparison plot: binomial variance vs simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_binom_resolved_by_k[plot_mask_2],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$",
#     linewidth=2
# )


# plt.plot(
#     time_grid_2[plot_mask_2],
#     var_s_2[plot_mask_2],
#     label=r"simulation variance of $s(t)$",
#     linestyle="--",
#     linewidth=2
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Simulation variance vs degree-resolved binomial variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# sum_{m} m phi_s_k_m,     sum_m m phi_i_s_k_m
# sum_{m} (k-m) phi_s_k_m, sum_m (k-m) phi_i_s_k_m
# ============================================================

m_vals_2 = np.arange(M_2)
k_vals_2 = np.arange(K_2)

m_grid_2 = m_vals_2[None, None, :]
mbar_grid_2 = k_vals_2[None, :, None] - m_grid_2

m_phi_s_k_2 = np.sum(m_grid_2 * phi_s_k_m_2, axis=2)
m_phi_i_k_2 = np.sum(m_grid_2 * phi_i_k_m_2, axis=2)

mbar_phi_s_k_2 = np.sum(mbar_grid_2 * phi_s_k_m_2, axis=2)
mbar_phi_i_k_2 = np.sum(mbar_grid_2 * phi_i_k_m_2, axis=2)

#print("m_phi_s_k_2 shape:", m_phi_s_k_2.shape)
#print("m_phi_i_k_2 shape:", m_phi_i_k_2.shape)
#print("mbar_phi_s_k_2 shape:", mbar_phi_s_k_2.shape)
#print("mbar_phi_i_k_2 shape:", mbar_phi_i_k_2.shape)

##############################################################
##############################################################
# E_{k1,k2}*phi_s_k1*phi_s_k2 parts that do not depend on the closure
##############################################################
##############################################################

# ============================================================
# sum_k E_{k,k} phi_s_k^2
# ============================================================

sum_Ekk_diag_phi_s_k_squared_2 = np.sum(
    Ekk_diag_2[None, :] * phi_s_k_2**2,
    axis=1
)

#print("sum_Ekk_diag_phi_s_squared_2 shape:", sum_Ekk_diag_phi_s_k_squared_2.shape)

# ============================================================
# sum_{k1} sum_{k2 != k1} E_{k1,k2} phi_s_k1 phi_s_k2
# ============================================================

phi_s_k1_times_phi_s_k2_2 = (
    phi_s_k_2[:, :, None]
    * phi_s_k_2[:, None, :]
)

sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2 = np.sum(
    Ekk_offdiag_2[None, :, :]
    * phi_s_k1_times_phi_s_k2_2,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2 shape:", sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2.shape)


sum_Ekk_full_phi_s_k1_times_phi_s_k2_2 = sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2 + sum_Ekk_diag_phi_s_k_squared_2


##############################################################
##############################################################
###################### "cavity" closure ######################
##############################################################
##############################################################

# ============================================================
# cavity_phi_s_k_2 = sum_{m=0}^{k-1} phi_s_{k,m}
# computed as full sum minus the m=k term
# ============================================================

phi_s_k_k_2 = np.zeros_like(phi_s_k_2) # its just the same shape as there is one per k

for k in range(K_2):
    phi_s_k_k_2[:, k] = phi_s_k_m_2[:, k, k]

cavity_phi_s_k_2 = phi_s_k_2 - phi_s_k_k_2

#print("cavity_phi_s_k_2 shape:", cavity_phi_s_k_2.shape)

# ============================================================
# cavity_theta_SS_{k1,k2}
#
# cavity_theta_SS_{k1,k2}(t)
# = cavity_phi_s_k1(t)
#   * mbar_phi_s_k2(t) / (mbar_phi_s_k2(t) + mbar_phi_i_k2(t))
# ============================================================

cavity_denom_mbar_k_2 = mbar_phi_s_k_2 + mbar_phi_i_k_2

cavity_frac_mbar_s_k_2 = np.zeros_like(mbar_phi_s_k_2, dtype=float)

np.divide(
    mbar_phi_s_k_2,
    cavity_denom_mbar_k_2,
    out=cavity_frac_mbar_s_k_2,
    where=(cavity_denom_mbar_k_2 > 0)
)

theta_SS_cavity_k1_k2_2 = (
    cavity_phi_s_k_2[:, :, None]
    * cavity_frac_mbar_s_k_2[:, None, :]
)

#print("frac_mbar_s_k_2 shape:", cavity_frac_mbar_s_k_2.shape)
#print("theta_SS_cavity_k1_k2_2 shape:", theta_SS_cavity_k1_k2_2.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_theta_SS_{k,k}
# ============================================================

theta_SS_cavity_k1_k1_2 = np.diagonal(
    theta_SS_cavity_k1_k2_2,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_cavity_2 = np.sum(
    Ekk_diag_2[None, :] * theta_SS_cavity_k1_k1_2,
    axis=1
)

#print("theta_SS_cavity_k1_k1_2 shape:", theta_SS_cavity_k1_k1_2.shape)
#print("sum_Ekk_diag_theta_SS_cavity_2 shape:", sum_Ekk_theta_SS_diag_cavity_2.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_2
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_cavity_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_cavity_2 = np.sum(
    Ekk_offdiag_2[None, :, :] * theta_SS_cavity_k1_k2_2,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_cavity_2 shape:", sum_Ekk_theta_SS_offdiag_cavity_2.shape)



# ============================================================
# cavity plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_diag_cavity_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_offdiag_cavity_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\theta^{\mathrm{cav}}_{k_2,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_diag_phi_s_k_squared_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\varphi_{s,k_2}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}$")
# plt.title(r"Different cavity contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_cavity
# ============================================================

static_var_diag_cavity_2 = (sum_Ekk_theta_SS_diag_cavity_2 - sum_Ekk_diag_phi_s_k_squared_2) / (N_vertices_in_GC_2**2)

#print("static_var_diag_cavity_2 shape:", static_var_diag_cavity_2.shape)

# ============================================================
# plot var_diag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_diag_cavity_2[plot_mask_2],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag cavity variance contribution")
# plt.title(r"Diagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_cavity
# ============================================================

static_var_offdiag_cavity_2 = (sum_Ekk_theta_SS_offdiag_cavity_2 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2) / (N_vertices_in_GC_2**2)

#print("static_var_offdiag_cavity_2 shape:", static_var_offdiag_cavity_2.shape)

# ============================================================
# plot static_var_offdiag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_offdiag_cavity_2[plot_mask_2],
#     linewidth=2,
#     label=r"$\left(\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\theta^{\mathrm{cav}}_{k_2,k_2} - \sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\varphi_{s,k_2}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag cavity variance contribution")
# plt.title(r"Offdiagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag cavity variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_diag_cavity_2[plot_mask_2],
#     linewidth=2,
#     label=r"diag cavity"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_offdiag_cavity_2[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static cavity variance contribution")
# plt.title(r"Static cavity variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_cavity
# ============================================================

static_var_full_cavity = static_var_binom_resolved_by_k + static_var_diag_cavity_2 + static_var_offdiag_cavity_2


# ============================================================
# plot static_var_full_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_cavity[plot_mask_2],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# plot static_var_full_cavity vs var_s_2
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_cavity[plot_mask_2],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     var_s_2[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
######################### closure b ##########################
##############################################################
##############################################################

# ============================================================
# closure b theta_SS_{k1,k2}
#
# theta_SS_b_{k1,k2}
# =
# mbar_phi_s_k1 * mbar_phi_s_k2
# /
# (
#   mbar_phi_s_k1 * mbar_phi_s_k2
# + mbar_phi_i_k1 * m_phi_s_k2
# + m_phi_s_k1    * mbar_phi_i_k2
# + m_phi_i_k1    * m_phi_i_k2
# )
# ============================================================

num_theta_SS_b_2 = (
    mbar_phi_s_k_2[:, :, None]
    * mbar_phi_s_k_2[:, None, :]
)

denom_theta_SS_b_2 = (
    mbar_phi_s_k_2[:, :, None] * mbar_phi_s_k_2[:, None, :]
    + mbar_phi_i_k_2[:, :, None] * m_phi_s_k_2[:, None, :]
    + m_phi_s_k_2[:, :, None]    * mbar_phi_i_k_2[:, None, :]
    + m_phi_i_k_2[:, :, None]    * m_phi_i_k_2[:, None, :]
)

theta_SS_closure_B_k1_k2_2 = np.zeros_like(num_theta_SS_b_2, dtype=float)

np.divide(
    num_theta_SS_b_2,
    denom_theta_SS_b_2,
    out=theta_SS_closure_B_k1_k2_2,
    where=(denom_theta_SS_b_2 > 0)
)

#print("theta_SS_closure_B_k1_k2_2 shape:", theta_SS_closure_B_k1_k2_2.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_closure_B{k,k}
# ============================================================

theta_SS_closure_B_k1_k1_2 = np.diagonal(
    theta_SS_closure_B_k1_k2_2,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_closure_B_2 = np.sum(
    Ekk_diag_2[None, :] * theta_SS_closure_B_k1_k1_2,
    axis=1
)

#print("theta_SS_closure_B_k1_k1_2 shape:", theta_SS_closure_B_k1_k1_2.shape)
#print("sum_Ekk_diag_theta_SS_closure_B_2 shape:", sum_Ekk_theta_SS_diag_closure_B_2.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_2
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_closure_B_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_closure_B_2 = np.sum(
    Ekk_offdiag_2[None, :, :] * theta_SS_closure_B_k1_k2_2,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_closure_B_2 shape:", sum_Ekk_theta_SS_offdiag_closure_B_2.shape)

# ============================================================
# closure b plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_diag_closure_B_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_offdiag_closure_B_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\theta^{\mathrm{B}}_{k_2,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_diag_phi_s_k_squared_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2[plot_mask_2] / (N_vertices_in_GC_2**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\varphi_{s,k_2}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}$")
# plt.title(r"Different closure b contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_closure_B
# ============================================================

static_var_diag_closure_B_2 = (sum_Ekk_theta_SS_diag_closure_B_2 - sum_Ekk_diag_phi_s_k_squared_2) / (N_vertices_in_GC_2**2)

#print("static_var_diag_closure_B_2 shape:", static_var_diag_closure_B_2.shape)

# ============================================================
# plot var_diag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_diag_closure_B_2[plot_mask_2],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag closure B variance contribution")
# plt.title(r"Diagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_closure_B
# ============================================================

static_var_offdiag_closure_B_2 = (sum_Ekk_theta_SS_offdiag_closure_B_2 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_2) / (N_vertices_in_GC_2**2)

#print("static_var_offdiag_closure_B_2 shape:", static_var_offdiag_closure_B_2.shape)

# ============================================================
# plot static_var_offdiag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_offdiag_closure_B_2[plot_mask_2],
#     linewidth=2,
#     label=r"$\left(\sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\theta^{\mathrm{B}}_{k_2,k_2} - \sum_{k_2}\sum_{k_2\neq k_2} E_{k_2,k_2}\varphi_{s,k_2}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag closure B variance contribution")
# plt.title(r"Offdiagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag closure B variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_diag_closure_B_2[plot_mask_2],
#     linewidth=2,
#     label=r"diag closure B"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_offdiag_closure_B_2[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static closure B variance contribution")
# plt.title(r"Static closure B variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_closure_B
# ============================================================

static_var_full_closure_B = static_var_binom_resolved_by_k + static_var_diag_closure_B_2 + static_var_offdiag_closure_B_2

# ============================================================
# plot static_var_full_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_closure_B[plot_mask_2],
#     linewidth=2,
#     label=r"binomial + diag closure B + offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static closure B variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot both full closure variances and the simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_cavity[plot_mask_2],
#     linewidth=2,
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_closure_B[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     var_s_2[plot_mask_2],
#     linewidth=2,
#     linestyle=":",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full closure variances vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
################### straight edge counting ###################
##############################################################
##############################################################

# ============================================================
# sum_k n_k sum_m m phi_s_{k,m}
# ============================================================

sum_n_k_mbar_phi_s_k_m_2 = np.sum(
    n_k_2[None, :] * mbar_phi_s_k_2,
    axis=1
)

#print("sum_n_k_m_phi_s_k_m_2 shape:", sum_n_k_m_phi_s_k_m_2.shape)

# ============================================================
# compare straight edge counting to closure B theta edge count
# ============================================================

# sum_Ekk_theta_SS_total_cavity_2 = (
#     sum_Ekk_theta_SS_diag_cavity_2
#     + sum_Ekk_theta_SS_offdiag_cavity_2
# )

# sum_Ekk_theta_SS_total_closure_B_2 = (
#     sum_Ekk_theta_SS_diag_closure_B_2
#     + sum_Ekk_theta_SS_offdiag_closure_B_2
# )

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_n_k_mbar_phi_s_k_m_2[plot_mask_2],
#     linewidth=2,
#     label=r"$\sum_k n_k \sum_m (k-m)\varphi_{s,k,m}$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_total_cavity_2[plot_mask_2],
#     linewidth=2,
#     linestyle=":",
#     label=r"$\sum E\theta^{\mathrm{cav}}$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     sum_Ekk_theta_SS_total_closure_B_2[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"$\sum E\theta^{\mathrm{B}}$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"edge count")
# plt.title(r"Straight edge count vs closure edge counts")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

##############################################################
##############################################################
############# straight edge counting as a closure ############
##############################################################
##############################################################

static_var_s_2um_n_k_mbar_phi_s_k_m_2 = static_var_binom_resolved_by_k + (sum_n_k_mbar_phi_s_k_m_2-sum_Ekk_full_phi_s_k1_times_phi_s_k2_2)/(N_vertices_in_GC_2**2)

# ============================================================
# plot straight edge-counting full variance vs other full variances
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_s_2um_n_k_mbar_phi_s_k_m_2[plot_mask_2],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_cavity[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_closure_B[plot_mask_2],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Non-simulation full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot straight edge-counting full variance vs other full variances + simulation
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_s_2um_n_k_mbar_phi_s_k_m_2[plot_mask_2],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_cavity[plot_mask_2],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     static_var_full_closure_B[plot_mask_2],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_2[plot_mask_2],
#     var_s_2[plot_mask_2],
#     linewidth=2,
#     linestyle="-.",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()





#############################################################################################################################
#############################################################################################################################
################################################# TIME DERIVATIVE PF VAR(S) #################################################
#############################################################################################################################
#############################################################################################################################

# ============================================================
# sum_k sum_m n_k phi_s_k_m * Binom(k-m, 2)
# susceptible-centered S-S-S wedges, unordered S selfs
# ============================================================

binom_mbar_2_grid_1 = np.where(
    mbar_grid_1 >= 2,
    mbar_grid_1 * (mbar_grid_1 - 1) / 2.0,
    0.0
)

sum_n_k_binom_mbar_2_phi_s_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_s_k_m_1 * binom_mbar_2_grid_1,
    axis=(1, 2)
)

SSS_1 = sum_n_k_binom_mbar_2_phi_s_k_m_1

# ============================================================
# sum_k sum_m n_k phi_s_k_m * m * (k-m)
# susceptible-centered S-S-I wedges
# ============================================================

m_mbar_grid_1 = m_grid_1 * mbar_grid_1

sum_n_k_m_mbar_phi_s_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_s_k_m_1 * m_mbar_grid_1,
    axis=(1, 2)
)

SSI_1 = sum_n_k_m_mbar_phi_s_k_m_1

# ============================================================
# sum_k sum_m n_k phi_s_k_m * Binom(m, 2)
# susceptible-centered I-S-I wedges, unordered I selfs
# ============================================================

binom_m_2_grid_1 = np.where(
    m_grid_1 >= 2,
    m_grid_1 * (m_grid_1 - 1) / 2.0,
    0.0
)

sum_n_k_binom_m_2_phi_s_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_s_k_m_1 * binom_m_2_grid_1,
    axis=(1, 2)
)

ISI_1 = sum_n_k_binom_m_2_phi_s_k_m_1

# ============================================================
# sum_k sum_m n_k phi_i_k_m * Binom(k-m, 2)
# infected-centered S-I-S wedges, unordered S selfs
# ============================================================

sum_n_k_binom_mbar_2_phi_i_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_i_k_m_1 * binom_mbar_2_grid_1,
    axis=(1, 2)
)

SIS_1 = sum_n_k_binom_mbar_2_phi_i_k_m_1

# ============================================================
# sum_k sum_m n_k phi_i_k_m * m * (k-m)
# infected-centered S-I-I wedges
# ============================================================

sum_n_k_m_mbar_phi_i_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_i_k_m_1 * m_mbar_grid_1,
    axis=(1, 2)
)

SII_1 = sum_n_k_m_mbar_phi_i_k_m_1

# ============================================================
# sum_k sum_m n_k phi_i_k_m * Binom(m, 2)
# infected-centered I-I-I wedges, unordered I selfs
# ============================================================

sum_n_k_binom_m_2_phi_i_k_m_1 = np.sum(
    n_k_1[None, :, None] * phi_i_k_m_1 * binom_m_2_grid_1,
    axis=(1, 2)
)

III_1 = sum_n_k_binom_m_2_phi_i_k_m_1

# ============================================================
# check: all centered wedge fractions should sum to 1
# ============================================================

wedge_sum_fraction_1 = (
    SSS_1 + SSI_1 + ISI_1 + SIS_1 + SII_1 + III_1
) / total_wedges_1

print(
    "max abs(all wedge fractions - 1):",
    np.max(np.abs(wedge_sum_fraction_1 - 1.0))
)

# ============================================================
# plot all centered wedge types normalized by total wedges
# ============================================================

# plt.figure(figsize=(9, 6))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     SSS_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     label=r"$[SSS]$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     SSI_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     label=r"$[SSI]$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     ISI_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     label=r"$[ISI]$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     SIS_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     linestyle="--",
#     label=r"$[SIS]$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     SII_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     linestyle="--",
#     label=r"$[SII]$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     III_1[plot_mask_1] / total_wedges_1,
#     linewidth=2,
#     linestyle="--",
#     label=r"$[III]$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"fraction of all centered wedges")
# plt.title(r"Centered wedge composition")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# local contribution to <S><[SI]>
#
# [<S><[SI]>]_local
# approx sum_{kS,kI,k} <[SI]_{kS,kI}>
#      * ( delta_{kS,k} + delta_{kI,k}
#          + (kS-1) n_k k / (N <k>)
#          + (kI-1) n_k k / (N <k>) )
#      * phi_s_k
# ============================================================

mean_k_1 = np.sum(n_k_1 * k_vals_1) / N_vertices_in_GC_1

# ------------------------------------------------------------
# denominator:
# D_SI(t) = sum_k n_k sum_m m phi_s(k,m)
#         = <[SI]>
# ------------------------------------------------------------

SI_denom_1 = np.sum(
    n_k_1[None, :] * m_phi_s_k_1,
    axis=1
)

# optional consistency check:
SI_denom_from_I_1 = np.sum(
    n_k_1[None, :] * mbar_phi_i_k_1,
    axis=1
)

print(
    "max abs SI denominator mismatch:",
    np.max(np.abs(SI_denom_1 - SI_denom_from_I_1))
)

# ------------------------------------------------------------
# numerator pieces:
#
# S-side SI stubs by kS:
# A_kS(t) = n_kS sum_mS mS phi_s(kS,mS)
#
# I-side SI stubs by kI:
# B_kI(t) = n_kI sum_mI (kI-mI) phi_i(kI,mI)
# ------------------------------------------------------------

SI_Sside_by_k_1 = n_k_1[None, :] * m_phi_s_k_1
SI_Iside_by_k_1 = n_k_1[None, :] * mbar_phi_i_k_1

# ------------------------------------------------------------
# <[SI]_{kS,kI}>
# shape: time x kS x kI
# ------------------------------------------------------------

SI_kS_kI_1 = np.zeros(
    (T_1, K_1, K_1),
    dtype=float
)

np.divide(
    SI_Sside_by_k_1[:, :, None] * SI_Iside_by_k_1[:, None, :],
    SI_denom_1[:, None, None],
    out=SI_kS_kI_1,
    where=(SI_denom_1[:, None, None] > 0)
)

# optional check: should reconstruct <[SI]>
SI_kS_kI_sum_1 = np.sum(SI_kS_kI_1, axis=(1, 2))

print(
    "max abs sum_kS_kI SI_kS_kI - SI_denom:",
    np.max(np.abs(SI_kS_kI_sum_1 - SI_denom_1))
)

# ------------------------------------------------------------
# local-position factor
# shape: kS x kI x k
# ------------------------------------------------------------

kS_grid_1 = k_vals_1[:, None, None]
kI_grid_1 = k_vals_1[None, :, None]
k_grid_1  = k_vals_1[None, None, :]

delta_kS_k_1 = (kS_grid_1 == k_grid_1).astype(float)
delta_kI_k_1 = (kI_grid_1 == k_grid_1).astype(float)

degree_k_stub_fraction_1 = (
    n_k_1[None, None, :] * k_grid_1
) / (N_vertices_in_GC_1 * mean_k_1)

neighbor_to_S_factor_1 = (kS_grid_1 - 1) * degree_k_stub_fraction_1
neighbor_to_I_factor_1 = (kI_grid_1 - 1) * degree_k_stub_fraction_1

# avoid negative factors for kS=0 or kI=0, though SI edges should not use them
neighbor_to_S_factor_1 = np.maximum(neighbor_to_S_factor_1, 0.0)
neighbor_to_I_factor_1 = np.maximum(neighbor_to_I_factor_1, 0.0)

local_position_factor_1 = (
    delta_kS_k_1
    + delta_kI_k_1
    + neighbor_to_S_factor_1
    + neighbor_to_I_factor_1
)

# ------------------------------------------------------------
# multiply by phi_s(k)
# shape after multiplication:
# time x kS x kI x k
# ------------------------------------------------------------

local_contribution_S_SI_closure_1_1 = np.sum(
    SI_kS_kI_1[:, :, :, None]
    * local_position_factor_1[None, :, :, :]
    * phi_s_k_1[:, None, None, :],
    axis=(1, 2, 3)
)

# ============================================================
# plot normalized local contribution to <S><[SI]>
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     local_contribution_S_SI_closure_1_1[plot_mask_1] / (N_vertices_in_GC_1**2),
#     linewidth=2,
#     label=r"$[\langle S\rangle\langle[SI]\rangle]_{\mathrm{local}}/N^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"normalized local contribution")
# plt.title(r"Normalized local contribution to $\langle S\rangle\langle[SI]\rangle$")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
#
#    dVar(S)/dt, 1st closure
#
# ============================================================

dVarS_dt_closure_1_1 = (2*beta*local_contribution_S_SI_closure_1_1 - beta * SI_1 -4*beta*SIS_1-2*beta*SSI_1)
dVars_dt_closure_1_1 =dVarS_dt_closure_1_1 / (N_vertices_in_GC_1**2) 

# ============================================================
# metadata for plot title
# ============================================================

k_min_cutoff_1 = int(k_values_1[populated_degrees].min())
k_max_cutoff_1 = int(Kmax)

lambda_1 = 5

plot_title_1 = (
    r"Closure 1 for $d\mathrm{Var}(s)/dt$" + "\n"
    + rf"$N_{{GC}}={N_vertices_in_GC_1}$, "
    + rf"$k_{{\min}}={k_min_cutoff_1}$, "
    + rf"$k_{{\max}}={k_max_cutoff_1}$, "
    + rf"$\lambda={lambda_1}$, "
    + rf"$\beta={beta}$, "
    + rf"ID: {filename_tag_1}"
)

# ============================================================
# plot dVar(s)/dt from closure 1
# ============================================================

# plt.figure(figsize=(10, 6))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVars_dt_closure_1_1[plot_mask_1],
#     linewidth=3,
#     label=r"closure 1: $d\mathrm{Var}(s)/dt$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1.5)

# plt.xlabel(r"$t$", fontsize=18)
# plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
# plt.title(plot_title_1, fontsize=18)

# plt.xticks(fontsize=15)
# plt.yticks(fontsize=15)

# plt.legend(fontsize=15)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# compare closure dVar(s)/dt with simulation numerical derivative
# ============================================================

# dVar_s_dt_sim_1 = np.gradient(var_s_1, time_grid_1)

# plot_title_comparison_1 = (
#     r"Closure 1 vs simulation for $d\mathrm{Var}(s)/dt$" + "\n"
#     + rf"$N_{{GC}}={N_vertices_in_GC_1}$, "
#     + rf"$k_{{\min}}={k_min_cutoff_1}$, "
#     + rf"$k_{{\max}}={k_max_cutoff_1}$, "
#     + rf"$\lambda={lambda_1}$, "
#     + rf"$\beta={beta}$, "
#     + rf"$N_r={N_processes_1}$, "
#     + rf"ID: {filename_tag_1}"
# )

# plt.figure(figsize=(10, 6))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVars_dt_closure_1_1[plot_mask_1],
#     linewidth=3,
# label=("\n"
#     r"closure 1: analytic $d\mathrm{Var}(s)/dt$ expression,"
#     "\n"
#     r"but using simulation values"
#     "\n"
#     r"─────────────────────────────────"
#     "\n"
#     "\n"
#     "\n"
# )
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVar_s_dt_sim_1[plot_mask_1],
#     linewidth=3,
#     linestyle="--",
#     label=(
#     r"simulation: numerical derivative of ""\n"
#     r"$\mathrm{Var}(s)="
#     r"\dfrac{1}{N_{GC}^2}"
#     r"\dfrac{1}{N_r-1}"
#     r"\sum_{r=1}^{N_r}"
#     r"\left(S^{(r)}-\overline{S}\right)^2$, "
#     r"$\overline{S}="
#     r"\dfrac{1}{N_r}"
#     r"\sum_{r=1}^{N_r}S^{(r)}$"
# ))

# plt.axhline(0.0, linestyle=":", linewidth=1.5)

# plt.xlabel(r"$t$", fontsize=18)
# plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
# plt.title(plot_title_comparison_1, fontsize=18)

# plt.xticks(fontsize=15)
# plt.yticks(fontsize=15)

# plt.legend(fontsize=15)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# compare closure dVar(s)/dt with simulation numerical derivative MULTIPLIED BY 10 FOR NO REASON
# ============================================================

# dVar_s_dt_sim_1 = np.gradient(var_s_1, time_grid_1)

# plot_title_comparison_1 = (
#     r"Closure 1 vs simulation for $d\mathrm{Var}(s)/dt$" + "\n"
#     + rf"$N_{{GC}}={N_vertices_in_GC_1}$, "
#     + rf"$k_{{\min}}={k_min_cutoff_1}$, "
#     + rf"$k_{{\max}}={k_max_cutoff_1}$, "
#     + rf"$\lambda={lambda_1}$, "
#     + rf"$\beta={beta}$, "
#     + rf"$N_r={N_processes_1}$, "
#     + rf"ID: {filename_tag_1}"
# )

# plt.figure(figsize=(10, 6))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVars_dt_closure_1_1[plot_mask_1]*10,
#     linewidth=3,
# label=("\n"
#     r"closure 1: analytic $d\mathrm{Var}(s)/dt$ expression,"
#     "\n"
#     r"but using simulation values"
#     "\n"
#     r"─────────────────────────────────"
#     "\n"
#     "\n"
#     "\n"
# )
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVar_s_dt_sim_1[plot_mask_1],
#     linewidth=3,
#     linestyle="--",
#     label=(
#     r"simulation: numerical derivative of ""\n"
#     r"$\mathrm{Var}(s)="
#     r"\dfrac{1}{N_{GC}^2}"
#     r"\dfrac{1}{N_r-1}"
#     r"\sum_{r=1}^{N_r}"
#     r"\left(S^{(r)}-\overline{S}\right)^2$,"
#     r"$\overline{S}="
#     r"\dfrac{1}{N_r}"
#     r"\sum_{r=1}^{N_r}S^{(r)}$"
# ))

# plt.axhline(0.0, linestyle=":", linewidth=1.5)

# plt.xlabel(r"$t$", fontsize=18)
# plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
# plt.title(plot_title_comparison_1, fontsize=18)

# plt.xticks(fontsize=15)
# plt.yticks(fontsize=15)

# plt.legend(fontsize=15)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


#=====================================================
#
#
# just the start
#
#=====================================================

# plot_mask_start_1 = time_grid_1 <= 0.1

# dVar_s_dt_sim_1 = np.gradient(var_s_1, time_grid_1)

# plot_title_comparison_1 = (
#     r"Closure 1 vs simulation for $d\mathrm{Var}(s)/dt$" + "\n"
#     + rf"$N_{{GC}}={N_vertices_in_GC_1}$, "
#     + rf"$k_{{\min}}={k_min_cutoff_1}$, "
#     + rf"$k_{{\max}}={k_max_cutoff_1}$, "
#     + rf"$\lambda={lambda_1}$, "
#     + rf"$\beta={beta}$, "
#     + rf"$N_r={N_processes_1}$, "
#     + rf"ID: {filename_tag_1}"
# )

# plt.figure(figsize=(10, 6))

# plt.plot(
#     time_grid_1[plot_mask_start_1],
#     dVars_dt_closure_1_1[plot_mask_start_1],
#     linewidth=3,
# label=("\n"
#     r"closure 1: analytic $d\mathrm{Var}(s)/dt$ expression,"
#     "\n"
#     r"but using simulation values"
#     "\n"
#     r"─────────────────────────────────"
#     "\n"
#     "\n"
#     "\n"
# )
# )

# plt.plot(
#     time_grid_1[plot_mask_start_1],
#     dVar_s_dt_sim_1[plot_mask_start_1],
#     linewidth=3,
#     linestyle="--",
#     label=(
#     r"simulation: numerical derivative of ""\n"
#     r"$\mathrm{Var}(s)="
#     r"\dfrac{1}{N_{GC}^2}"
#     r"\dfrac{1}{N_r-1}"
#     r"\sum_{r=1}^{N_r}"
#     r"\left(S^{(r)}-\overline{S}\right)^2$,"
#     r"$\overline{S}="
#     r"\dfrac{1}{N_r}"
#     r"\sum_{r=1}^{N_r}S^{(r)}$"
# ))

# plt.axhline(0.0, linestyle=":", linewidth=1.5)

# plt.xlabel(r"$t$", fontsize=18)
# plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
# plt.title(plot_title_comparison_1, fontsize=18)

# plt.xticks(fontsize=15)
# plt.yticks(fontsize=15)

# plt.legend(fontsize=15)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# local contribution to <S><[SI]> -- closure 2
#
# A_k = n_k sum_m m phi_s(k,m)
# B_k = n_k sum_m (k-m) phi_i(k,m)
#
# collapsed version of:
# sum_{k1,k2,k} A_{k1} B_{k2}/[SI]
#   * local_position_factor(k1,k2,k)
#   * phi_s(k)
# ============================================================

A_SI_Sside_by_k_1 = SI_Sside_by_k_1      # shape: time x k
B_SI_Iside_by_k_1 = SI_Iside_by_k_1      # shape: time x k

# ------------------------------------------------------------
# phi(S) = <S>/N
# This is exactly the phi(S) appearing in your final written equality.
# ------------------------------------------------------------

phi_S_1 = np.sum(
    n_k_1[None, :] * phi_s_k_1,
    axis=1
) / N_vertices_in_GC_1


# ------------------------------------------------------------
# self terms:
#
# sum_k1 A_k1 phi_s(k1)
# +
# sum_k2 B_k2 phi_s(k2)
# ------------------------------------------------------------

closure_2_self_S_term_1 = np.sum(
    A_SI_Sside_by_k_1 * phi_s_k_1,
    axis=1
)

closure_2_self_I_term_1 = np.sum(
    B_SI_Iside_by_k_1 * phi_s_k_1,
    axis=1
)

# ------------------------------------------------------------
# neighbor terms:
#
# phi(S) * sum_k1 A_k1 (k1 - 1)
# +
# phi(S) * sum_k2 B_k2 (k2 - 1)
# ------------------------------------------------------------

k_minus_1_1 = k_vals_1[None, :] - 1

closure_2_neighbor_S_term_1 = (
    np.sum(A_SI_Sside_by_k_1 * k_minus_1_1, axis=1)
    * phi_S_1
)

closure_2_neighbor_I_term_1 = (
    np.sum(B_SI_Iside_by_k_1 * k_minus_1_1, axis=1)
    * phi_S_1
)

# ------------------------------------------------------------
# full local contribution, closure 2
# ------------------------------------------------------------

local_contribution_S_SI_closure_2_1 = (
    closure_2_self_S_term_1
    + closure_2_self_I_term_1
    + closure_2_neighbor_S_term_1
    + closure_2_neighbor_I_term_1
)

# ============================================================
#
#    dVar(S)/dt, closure 2
#
# ============================================================

dVarS_dt_closure_2_1 = (
    2 * beta * local_contribution_S_SI_closure_2_1
    - beta * SI_1
    - 4 * beta * SIS_1
    - 2 * beta * SSI_1
)

dVars_dt_closure_2_1 = dVarS_dt_closure_2_1 / (N_vertices_in_GC_1**2)

# ============================================================
# compare closure 1 and closure 2 for dVar(s)/dt
# ============================================================

# dVar_s_dt_sim_1 = np.gradient(var_s_1, time_grid_1)

# plot_title_closure_1_vs_2 = (
#     r"Closure 1 vs Closure 2 for $d\mathrm{Var}(s)/dt$" + "\n"
#     + rf"$N_{{GC}}={N_vertices_in_GC_1}$, "
#     + rf"$k_{{\min}}={k_min_cutoff_1}$, "
#     + rf"$k_{{\max}}={k_max_cutoff_1}$, "
#     + rf"$\lambda={lambda_1}$, "
#     + rf"$\beta={beta}$, "
#     + rf"$N_r={N_processes_1}$, "
#     + rf"ID: {filename_tag_1}"
# )

# plt.figure(figsize=(10, 6))

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVars_dt_closure_1_1[plot_mask_1],
#     linewidth=3,
#     label=r"closure 1"
# )

# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVars_dt_closure_2_1[plot_mask_1],
#     linewidth=3,
#     linestyle="--",
#     label=r"closure 2"
# )
# '''
# plt.plot(
#     time_grid_1[plot_mask_1],
#     dVar_s_dt_sim_1[plot_mask_1],
#     linewidth=3,
#     linestyle=":",
#     label=r"simulation numerical derivative"
# )'''

# plt.axhline(0.0, linestyle="-.", linewidth=1.5)

# plt.xlabel(r"$t$", fontsize=18)
# plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
# plt.title(plot_title_closure_1_vs_2, fontsize=18)

# plt.xticks(fontsize=15)
# plt.yticks(fontsize=15)

# plt.legend(fontsize=15)
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

##########################################################################
################################## SIM 3 #################################
##########################################################################

# ============================================================
# paths & settings
# ============================================================

beta_3 = 1.0

base_dir_3 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602134831/N100_k5"

curves_dir_3 = Path(f"{base_dir_3}/Curves")
graphs_dir_3 = Path(f"{base_dir_3}/Graphs")

instance_number_3 = 0
N_processes_3 = 10000

filename_tag_3 = "SIsimUNDIRECTED20260602134831"

# this is the global cutoff used in simulation
Kmax = 20

t_max_3 = 4



# ====================================================================
# some loading
# ====================================================================

files_graphs_3 = sorted(graphs_dir_3.glob("graph*.npz"))

files_graphs_3 = [f for f in files_graphs_3 if filename_tag_3 in f.name]

f = files_graphs_3[instance_number_3]
d = np.load(f)

N_vertices_in_GC_3 = int(d["N_vertices_in_LCC"])
v1_3 = np.asarray(d["v1_sorted"], dtype=np.int32)
v2_3 = np.asarray(d["v2_sorted_by_v1"], dtype=np.int32)

# IMPORTANT:
# this makes Ekk[k, kprime] use the actual degree values as indices
k_values_3 = np.arange(Kmax + 1, dtype=np.int32)

deg_3 = np.zeros(N_vertices_in_GC_3, dtype=np.int32)

np.add.at(deg_3, v1_3, 1)
np.add.at(deg_3, v2_3, 1)

# ====================================================================
# degree distribution from the actual graph P(k)
# ====================================================================

n_k_3 = np.bincount(deg_3.astype(int), minlength=Kmax + 1) # n_k is here!!!
Pk_3 = n_k_3 / N_vertices_in_GC_3
populated_degrees = Pk_3 > 0

Pk_normalization_check_3 = np.sum(Pk_3)
print(f"sum_k P(k) = {Pk_normalization_check_3}")

# ============================================================
# calculate Ekk - it is upper triangular, mind that!
# ============================================================

k_to_idx_3 = {int(k): i for i, k in enumerate(k_values_3)}

Ekk_3 = np.zeros((len(k_values_3), len(k_values_3)), dtype=np.float64)

d1_3 = deg_3[v1_3]
d2_3 = deg_3[v2_3]

for a, b in zip(d1_3, d2_3):
    a = int(a)
    b = int(b)

    if a not in k_to_idx_3 or b not in k_to_idx_3:
        continue

    # force upper triangular storage
    k_low = min(a, b)
    k_high = max(a, b)

    ia = k_to_idx_3[k_low]
    ib = k_to_idx_3[k_high]

    Ekk_3[ia, ib] += 1.0

# ============================================================
# sepparate Ekk to diagonal and offdiagonal - the offdiagonal is symetrised to count every edge twice!
# ============================================================

Ekk_diag_3 = np.diag(Ekk_3)

Ekk_offdiag_3 = Ekk_3 + Ekk_3.T - 2*np.diag(np.diag(Ekk_3))

# ============================================================
# some graph & Ekk info printing
# ============================================================

total_edges_3 = Ekk_3.sum()
total_wedges_3 = np.sum(n_k_3 * (k_values_3 * (k_values_3 - 1) / 2.0))

#print("Ekk shape:", Ekk_3.shape)
print("k_values:", k_values_3)
print("max degree in graph:", deg_3.max())
print("total Ekk count:", total_edges_3)
print("total wedge count:", total_wedges_3 )


#=============================================================
#
# triangle counting
#
#=============================================================

def count_triangles_edge_list(N_vertices, v1, v2):
    neigh = [set() for _ in range(N_vertices)]

    for a, b in zip(v1, v2):
        a = int(a)
        b = int(b)

        if a == b:
            continue

        neigh[a].add(b)
        neigh[b].add(a)

    triangles = 0

    # count only ordered triples u < v < w
    for u in range(N_vertices):
        Nu_greater = [v for v in neigh[u] if v > u]

        for v in Nu_greater:
            triangles += sum(
                1 for w in Nu_greater
                if w > v and w in neigh[v]
            )

    return triangles

triangles_3 = count_triangles_edge_list(
    N_vertices_in_GC_3,
    v1_3,
    v2_3
)

print("number of triangles in graph 1:", triangles_3)
print("total_wedges in graph 1:", total_wedges_3)
print("triangles/total_wedges in graph 1:", triangles_3/total_wedges_3)

# ============================================================
# loading s_{k,m} and i_{k,m}
# ============================================================

files_curves_3 = sorted(curves_dir_3.glob("curves_instanceNo*.npz"))

files_curves_3 = [f for f in files_curves_3 if filename_tag_3 in f.name]

matches = []

for f in files_curves_3:
    d = np.load(f)

    inst = int(d["instance_number"])
    nproc = int(d["N_processes"])

    if inst == instance_number_3 and nproc == N_processes_3:
        matches.append(f)

if len(matches) == 0:
    raise RuntimeError(
        f"No file found for instance_number={instance_number_3}, "
        f"N_processes={N_processes_3}, filename_tag='{filename_tag_3}'"
    )

if len(matches) > 1:
    print("Warning: multiple matching files found. Using the first one:")
    for f in matches:
        print("   ", f)

f = matches[0]
d = np.load(f)

# -------------------------------
# robust key reader
# handles both var_s_3km and var_Skm style names
# -------------------------------
def get_key(*possible_keys):
    for key in possible_keys:
        if key in d.files:
            return d[key]
    raise KeyError(f"None of these keys found: {possible_keys}")

time_grid_3 = d["time_grid"]
plot_mask_3 = time_grid_3 <= t_max_3

mean_fractions_3 = d["mean_fractions"]
var_fractions_3 = d["var_fractions"]

mean_skm_3 = d["mean_skm"]
mean_ikm_3 = d["mean_ikm"]

var_s_3km_3 = get_key("var_skm", "var_Skm")
var_i_3km_3 = get_key("var_ikm", "var_Ikm")

# -------------------------------
# extract s(t), i(t)
# assumes SI model:
# state 0 = S
# state 1 = I
# -------------------------------
s = mean_fractions_3[:, 0]
i = mean_fractions_3[:, 1]

var_s_3 = var_fractions_3[:, 0]
var_i_3 = var_fractions_3[:, 1]

# ============================================================
# normalize m-resolved s_{k,m} and i_{k,m} by P(k) first
# then calculate normalized s_k and i_k
# ============================================================

# mean_skm_3 shape:
# time x k x m
#
# Pk_3 shape:
# k

phi_s_k_m_3 = np.zeros_like(mean_skm_3, dtype=float)
phi_i_k_m_3 = np.zeros_like(mean_ikm_3, dtype=float)

T_3, K_3, M_3 = phi_s_k_m_3.shape

np.divide(
    mean_skm_3,
    Pk_3[None, :, None],
    out=phi_s_k_m_3,
    where=(Pk_3[None, :, None] > 0)
)

np.divide(
    mean_ikm_3,
    Pk_3[None, :, None],
    out=phi_i_k_m_3,
    where=(Pk_3[None, :, None] > 0)
)

# now sum over m
phi_s_k_3 = np.sum(phi_s_k_m_3, axis=2)
phi_i_k_3 = np.sum(phi_i_k_m_3, axis=2)

#print("phi_s_k_m_3 shape:", phi_s_k_m_3.shape)
#print("phi_i_k_m_3 shape:", phi_i_k_m_3.shape)

#print("phi_s_k_3 shape:", phi_s_k_3.shape)
#print("phi_i_k_3 shape:", phi_i_k_3.shape)

print(
    "max abs phi_s_k_3 + phi_i_k_3 - 1:",
    np.max(np.abs(phi_s_k_3[:, populated_degrees] + phi_i_k_3[:, populated_degrees] - 1.0))
)

# ============================================================
# binomial (by k) part of the variance
# ============================================================

static_var_binom_resolved_by_k = np.sum(n_k_3[None, :]*phi_s_k_3*(1-phi_s_k_3), axis = 1)/(N_vertices_in_GC_3**2)

# ============================================================
# plot binomial variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_binom_resolved_by_k[plot_mask_3],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"binomial variance")
# plt.title("Binomial variance resolved by degree")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# comparison plot: binomial variance vs simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_binom_resolved_by_k[plot_mask_3],
#     label=r"$\sum_k n_k \varphi_{s,k}(1-\varphi_{s,k})/N_{GC}^2$",
#     linewidth=2
# )


# plt.plot(
#     time_grid_3[plot_mask_3],
#     var_s_3[plot_mask_3],
#     label=r"simulation variance of $s(t)$",
#     linestyle="--",
#     linewidth=2
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Simulation variance vs degree-resolved binomial variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# sum_{m} m phi_s_k_m,     sum_m m phi_i_s_k_m
# sum_{m} (k-m) phi_s_k_m, sum_m (k-m) phi_i_s_k_m
# ============================================================

m_vals_3 = np.arange(M_3)
k_vals_3 = np.arange(K_3)

m_grid_3 = m_vals_3[None, None, :]
mbar_grid_3 = k_vals_3[None, :, None] - m_grid_3

m_phi_s_k_3 = np.sum(m_grid_3 * phi_s_k_m_3, axis=2)
m_phi_i_k_3 = np.sum(m_grid_3 * phi_i_k_m_3, axis=2)

mbar_phi_s_k_3 = np.sum(mbar_grid_3 * phi_s_k_m_3, axis=2)
mbar_phi_i_k_3 = np.sum(mbar_grid_3 * phi_i_k_m_3, axis=2)

#print("m_phi_s_k_3 shape:", m_phi_s_k_3.shape)
#print("m_phi_i_k_3 shape:", m_phi_i_k_3.shape)
#print("mbar_phi_s_k_3 shape:", mbar_phi_s_k_3.shape)
#print("mbar_phi_i_k_3 shape:", mbar_phi_i_k_3.shape)

##############################################################
##############################################################
# E_{k1,k2}*phi_s_k1*phi_s_k2 parts that do not depend on the closure
##############################################################
##############################################################

# ============================================================
# sum_k E_{k,k} phi_s_k^2
# ============================================================

sum_Ekk_diag_phi_s_k_squared_3 = np.sum(
    Ekk_diag_3[None, :] * phi_s_k_3**2,
    axis=1
)

#print("sum_Ekk_diag_phi_s_squared_3 shape:", sum_Ekk_diag_phi_s_k_squared_3.shape)

# ============================================================
# sum_{k1} sum_{k2 != k1} E_{k1,k2} phi_s_k1 phi_s_k2
# ============================================================

phi_s_k1_times_phi_s_k2_3 = (
    phi_s_k_3[:, :, None]
    * phi_s_k_3[:, None, :]
)

sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3 = np.sum(
    Ekk_offdiag_3[None, :, :]
    * phi_s_k1_times_phi_s_k2_3,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3 shape:", sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3.shape)


sum_Ekk_full_phi_s_k1_times_phi_s_k2_3 = sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3 + sum_Ekk_diag_phi_s_k_squared_3


##############################################################
##############################################################
###################### "cavity" closure ######################
##############################################################
##############################################################

# ============================================================
# cavity_phi_s_k_3 = sum_{m=0}^{k-1} phi_s_{k,m}
# computed as full sum minus the m=k term
# ============================================================

phi_s_k_k_3 = np.zeros_like(phi_s_k_3) # its just the same shape as there is one per k

for k in range(K_3):
    phi_s_k_k_3[:, k] = phi_s_k_m_3[:, k, k]

cavity_phi_s_k_3 = phi_s_k_3 - phi_s_k_k_3

#print("cavity_phi_s_k_3 shape:", cavity_phi_s_k_3.shape)

# ============================================================
# cavity_theta_SS_{k1,k2}
#
# cavity_theta_SS_{k1,k2}(t)
# = cavity_phi_s_k1(t)
#   * mbar_phi_s_k2(t) / (mbar_phi_s_k2(t) + mbar_phi_i_k2(t))
# ============================================================

cavity_denom_mbar_k_3 = mbar_phi_s_k_3 + mbar_phi_i_k_3

cavity_frac_mbar_s_k_3 = np.zeros_like(mbar_phi_s_k_3, dtype=float)

np.divide(
    mbar_phi_s_k_3,
    cavity_denom_mbar_k_3,
    out=cavity_frac_mbar_s_k_3,
    where=(cavity_denom_mbar_k_3 > 0)
)

theta_SS_cavity_k1_k2_3 = (
    cavity_phi_s_k_3[:, :, None]
    * cavity_frac_mbar_s_k_3[:, None, :]
)

#print("frac_mbar_s_k_3 shape:", cavity_frac_mbar_s_k_3.shape)
#print("theta_SS_cavity_k1_k2_3 shape:", theta_SS_cavity_k1_k2_3.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_theta_SS_{k,k}
# ============================================================

theta_SS_cavity_k1_k1_3 = np.diagonal(
    theta_SS_cavity_k1_k2_3,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_cavity_3 = np.sum(
    Ekk_diag_3[None, :] * theta_SS_cavity_k1_k1_3,
    axis=1
)

#print("theta_SS_cavity_k1_k1_3 shape:", theta_SS_cavity_k1_k1_3.shape)
#print("sum_Ekk_diag_theta_SS_cavity_3 shape:", sum_Ekk_theta_SS_diag_cavity_3.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_3
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_cavity_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_cavity_3 = np.sum(
    Ekk_offdiag_3[None, :, :] * theta_SS_cavity_k1_k2_3,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_cavity_3 shape:", sum_Ekk_theta_SS_offdiag_cavity_3.shape)



# ============================================================
# cavity plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_diag_cavity_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_offdiag_cavity_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\theta^{\mathrm{cav}}_{k_3,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_diag_phi_s_k_squared_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\varphi_{s,k_3}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k}$")
# plt.title(r"Different cavity contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_cavity
# ============================================================

static_var_diag_cavity_3 = (sum_Ekk_theta_SS_diag_cavity_3 - sum_Ekk_diag_phi_s_k_squared_3) / (N_vertices_in_GC_3**2)

#print("static_var_diag_cavity_3 shape:", static_var_diag_cavity_3.shape)

# ============================================================
# plot var_diag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_diag_cavity_3[plot_mask_3],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{cav}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag cavity variance contribution")
# plt.title(r"Diagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_cavity
# ============================================================

static_var_offdiag_cavity_3 = (sum_Ekk_theta_SS_offdiag_cavity_3 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3) / (N_vertices_in_GC_3**2)

#print("static_var_offdiag_cavity_3 shape:", static_var_offdiag_cavity_3.shape)

# ============================================================
# plot static_var_offdiag_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_offdiag_cavity_3[plot_mask_3],
#     linewidth=2,
#     label=r"$\left(\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\theta^{\mathrm{cav}}_{k_3,k_2} - \sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\varphi_{s,k_3}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag cavity variance contribution")
# plt.title(r"Offdiagonal cavity variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag cavity variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_diag_cavity_3[plot_mask_3],
#     linewidth=2,
#     label=r"diag cavity"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_offdiag_cavity_3[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static cavity variance contribution")
# plt.title(r"Static cavity variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_cavity
# ============================================================

static_var_full_cavity = static_var_binom_resolved_by_k + static_var_diag_cavity_3 + static_var_offdiag_cavity_3


# ============================================================
# plot static_var_full_cavity
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_cavity[plot_mask_3],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# plot static_var_full_cavity vs var_s_3
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_cavity[plot_mask_3],
#     linewidth=2,
#     label=r"binomial + diag cavity + offdiag cavity"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     var_s_3[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static cavity variance vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
######################### closure b ##########################
##############################################################
##############################################################

# ============================================================
# closure b theta_SS_{k1,k2}
#
# theta_SS_b_{k1,k2}
# =
# mbar_phi_s_k1 * mbar_phi_s_k2
# /
# (
#   mbar_phi_s_k1 * mbar_phi_s_k2
# + mbar_phi_i_k1 * m_phi_s_k2
# + m_phi_s_k1    * mbar_phi_i_k2
# + m_phi_i_k1    * m_phi_i_k2
# )
# ============================================================

num_theta_SS_b_3 = (
    mbar_phi_s_k_3[:, :, None]
    * mbar_phi_s_k_3[:, None, :]
)

denom_theta_SS_b_3 = (
    mbar_phi_s_k_3[:, :, None] * mbar_phi_s_k_3[:, None, :]
    + mbar_phi_i_k_3[:, :, None] * m_phi_s_k_3[:, None, :]
    + m_phi_s_k_3[:, :, None]    * mbar_phi_i_k_3[:, None, :]
    + m_phi_i_k_3[:, :, None]    * m_phi_i_k_3[:, None, :]
)

theta_SS_closure_B_k1_k2_3 = np.zeros_like(num_theta_SS_b_3, dtype=float)

np.divide(
    num_theta_SS_b_3,
    denom_theta_SS_b_3,
    out=theta_SS_closure_B_k1_k2_3,
    where=(denom_theta_SS_b_3 > 0)
)

#print("theta_SS_closure_B_k1_k2_3 shape:", theta_SS_closure_B_k1_k2_3.shape)

# ============================================================
# (diagonal part) sum_{k} E_{k,k} cavity_closure_B{k,k}
# ============================================================

theta_SS_closure_B_k1_k1_3 = np.diagonal(
    theta_SS_closure_B_k1_k2_3,
    axis1=1,
    axis2=2
)

sum_Ekk_theta_SS_diag_closure_B_3 = np.sum(
    Ekk_diag_3[None, :] * theta_SS_closure_B_k1_k1_3,
    axis=1
)

#print("theta_SS_closure_B_k1_k1_3 shape:", theta_SS_closure_B_k1_k1_3.shape)
#print("sum_Ekk_diag_theta_SS_closure_B_3 shape:", sum_Ekk_theta_SS_diag_closure_B_3.shape)

# ============================================================
# offdiagonal contribution using symmetric Ekk_offdiag_3
#
# sum_{k1} sum_{k2 != k1} E^{offdiag}_{k1,k2}
#     theta_SS_closure_B_{k1,k2}
# ============================================================

sum_Ekk_theta_SS_offdiag_closure_B_3 = np.sum(
    Ekk_offdiag_3[None, :, :] * theta_SS_closure_B_k1_k2_3,
    axis=(1, 2)
)

#print("sum_Ekk_offdiag_theta_SS_closure_B_3 shape:", sum_Ekk_theta_SS_offdiag_closure_B_3.shape)

# ============================================================
# closure b plot by parts
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_diag_closure_B_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     label=r"$diag: \sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_offdiag_closure_B_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag: $\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\theta^{\mathrm{B}}_{k_3,k_2}/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_diag_phi_s_k_squared_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle=":",
#     label=r"diag: $\sum_k E_{k,k}\varphi_{s,k}^2/N_{GC}^2$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3[plot_mask_3] / (N_vertices_in_GC_3**2),
#     linewidth=2,
#     linestyle="-.",
#     label=r"offdiag: $\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\varphi_{s,k_3}\varphi_{s,k_2}/N_{GC}^2$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"$\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k}$")
# plt.title(r"Different closure b contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_diag_closure_B
# ============================================================

static_var_diag_closure_B_3 = (sum_Ekk_theta_SS_diag_closure_B_3 - sum_Ekk_diag_phi_s_k_squared_3) / (N_vertices_in_GC_3**2)

#print("static_var_diag_closure_B_3 shape:", static_var_diag_closure_B_3.shape)

# ============================================================
# plot var_diag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_diag_closure_B_3[plot_mask_3],
#     linewidth=2,
#     label=r"$\left(\sum_k E_{k,k}\theta^{\mathrm{B}}_{k,k} - \sum_k E_{k,k}\varphi_{s,k}^2\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static diag closure B variance contribution")
# plt.title(r"Diagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_offdiag_closure_B
# ============================================================

static_var_offdiag_closure_B_3 = (sum_Ekk_theta_SS_offdiag_closure_B_3 - sum_Ekk_offdiag_phi_s_k1_times_phi_s_k2_3) / (N_vertices_in_GC_3**2)

#print("static_var_offdiag_closure_B_3 shape:", static_var_offdiag_closure_B_3.shape)

# ============================================================
# plot static_var_offdiag_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_offdiag_closure_B_3[plot_mask_3],
#     linewidth=2,
#     label=r"$\left(\sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\theta^{\mathrm{B}}_{k_3,k_2} - \sum_{k_3}\sum_{k_2\neq k_3} E_{k_3,k_2}\varphi_{s,k_3}\varphi_{s,k_2}\right)/N_{GC}^2$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static offdiag closure B variance contribution")
# plt.title(r"Offdiagonal closure B variance contribution")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot static diag and offdiag closure B variance contributions
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_diag_closure_B_3[plot_mask_3],
#     linewidth=2,
#     label=r"diag closure B"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_offdiag_closure_B_3[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"static closure B variance contribution")
# plt.title(r"Static closure B variance contributions")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# static_var_full_closure_B
# ============================================================

static_var_full_closure_B = static_var_binom_resolved_by_k + static_var_diag_closure_B_3 + static_var_offdiag_closure_B_3

# ============================================================
# plot static_var_full_closure_B
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_closure_B[plot_mask_3],
#     linewidth=2,
#     label=r"binomial + diag closure B + offdiag closure B"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full static closure B variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot both full closure variances and the simulation variance
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_cavity[plot_mask_3],
#     linewidth=2,
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_closure_B[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     var_s_3[plot_mask_3],
#     linewidth=2,
#     linestyle=":",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full closure variances vs simulation variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


##############################################################
##############################################################
################### straight edge counting ###################
##############################################################
##############################################################

# ============================================================
# sum_k n_k sum_m m phi_s_{k,m}
# ============================================================

# ============================================================
# SS_3 = 1/2 sum_k n_k sum_m (k-m) phi_s_{k,m}
# once-counted number of SS edges
# ============================================================

SS_3 = 0.5 * np.sum(
    n_k_3[None, :] * mbar_phi_s_k_3,
    axis=1
)

# ============================================================
# SI_3 = sum_k n_k sum_m m phi_s_{k,m}
# once-counted number of SI edges
# ============================================================

SI_3 = np.sum(
    n_k_3[None, :] * m_phi_s_k_3,
    axis=1
)

# optional consistency check:
# same SI count from infected side:
# sum_k n_k sum_m (k-m) phi_i_{k,m}
SI_3_from_I = np.sum(
    n_k_3[None, :] * mbar_phi_i_k_3,
    axis=1
)

print(
    "max abs SI_3 - SI_3_from_I:",
    np.max(np.abs(SI_3 - SI_3_from_I))
)

# ============================================================
# II_3 = 1/2 sum_k n_k sum_m m phi_i_{k,m}
# once-counted number of II edges
# ============================================================

II_3 = 0.5 * np.sum(
    n_k_3[None, :] * m_phi_i_k_3,
    axis=1
)

# ============================================================
# optional total-edge consistency check
# SS + SI + II should equal total_edges_3
# ============================================================

total_edges_from_states_3 = SS_3 + SI_3 + II_3

print(
    "max abs SS_3 + SI_3 + II_3 - total_edges_3:",
    np.max(np.abs(total_edges_from_states_3 - total_edges_3))
)

print("SS_3 shape:", SS_3.shape)
print("SI_3 shape:", SI_3.shape)
print("II_3 shape:", II_3.shape)

# ============================================================
# compare straight edge counting to closure B theta edge count
# ============================================================

# sum_Ekk_theta_SS_total_cavity_3 = (
#     sum_Ekk_theta_SS_diag_cavity_3
#     + sum_Ekk_theta_SS_offdiag_cavity_3
# )

# sum_Ekk_theta_SS_total_closure_B_3 = (
#     sum_Ekk_theta_SS_diag_closure_B_3
#     + sum_Ekk_theta_SS_offdiag_closure_B_3
# )

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_n_k_mbar_phi_s_k_m_3[plot_mask_3],
#     linewidth=2,
#     label=r"$\sum_k n_k \sum_m (k-m)\varphi_{s,k,m}$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_total_cavity_3[plot_mask_3],
#     linewidth=2,
#     linestyle=":",
#     label=r"$\sum E\theta^{\mathrm{cav}}$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     sum_Ekk_theta_SS_total_closure_B_3[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"$\sum E\theta^{\mathrm{B}}$"
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"edge count")
# plt.title(r"Straight edge count vs closure edge counts")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

##############################################################
##############################################################
############# straight edge counting as a closure ############
##############################################################
##############################################################

static_var_s_3um_n_k_mbar_phi_s_k_m_3 = static_var_binom_resolved_by_k + (SS_3-sum_Ekk_full_phi_s_k1_times_phi_s_k2_3)/(N_vertices_in_GC_3**2)

# ============================================================
# plot straight edge-counting full variance vs other full variances
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_s_3um_n_k_mbar_phi_s_k_m_3[plot_mask_3],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_cavity[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_closure_B[plot_mask_3],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Non-simulation full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# ============================================================
# plot straight edge-counting full variance vs other full variances + simulation
# ============================================================

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_s_3um_n_k_mbar_phi_s_k_m_3[plot_mask_3],
#     linewidth=2,
#     label=r"straight edge-counting closure"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_cavity[plot_mask_3],
#     linewidth=2,
#     linestyle="--",
#     label=r"full cavity variance"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     static_var_full_closure_B[plot_mask_3],
#     linewidth=2,
#     linestyle=":",
#     label=r"full closure B variance"
# )

# plt.plot(
#     time_grid_3[plot_mask_3],
#     var_s_3[plot_mask_3],
#     linewidth=2,
#     linestyle="-.",
#     label=r"simulation variance of $s(t)$"
# )

# plt.axhline(0.0, linestyle="-.", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.title(r"Full variance comparison")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

#############################################################################################################################
#############################################################################################################################
################################################### simulation comparison ###################################################
#############################################################################################################################
#############################################################################################################################


# ============================================================
# plot SIM 1 and SIM 2 simulation variances together
# ============================================================

# t_max_common = min(
#     t_max_1,
#     t_max_2,
#     time_grid_1.max(),
#     time_grid_2.max(),
#     time_grid_3.max()
# )

# plot_mask_1_common = time_grid_1 <= t_max_common
# plot_mask_2_common = time_grid_2 <= t_max_common
# plot_mask_3_common = time_grid_3 <= t_max_common

# plt.figure(figsize=(8, 5))

# plt.plot(
#     time_grid_1[plot_mask_1_common],
#     var_s_1[plot_mask_1_common],
#     linewidth=2,
#     label=fr"SIM 1: variance of $s(t)$, $N={N_vertices_in_GC_1}$"
# )

# plt.plot(
#     time_grid_1[plot_mask_1_common],
#     var_i_1[plot_mask_1_common],
#     linewidth=2,
#     label=fr"SIM 1: variance of $i(t)$, $N={N_vertices_in_GC_1}$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2_common],
#     var_s_2[plot_mask_2_common],
#     linewidth=2,
#     linestyle="--",
#     label=fr"SIM 2: variance of $s(t)$, $N={N_vertices_in_GC_2}$"
# )

# plt.plot(
#     time_grid_2[plot_mask_2_common],
#     var_i_2[plot_mask_2_common],
#     linewidth=2,
#     linestyle="--",
#     label=fr"SIM 2: variance of $i(t)$, $N={N_vertices_in_GC_2}$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3_common],
#     var_s_3[plot_mask_3_common],
#     linewidth=2,
#     linestyle="--",
#     label=fr"SIM 3: variance of $s(t)$, $N={N_vertices_in_GC_3}$"
# )

# plt.plot(
#     time_grid_3[plot_mask_3_common],
#     var_i_3[plot_mask_3_common],
#     linewidth=2,
#     linestyle="--",
#     label=fr"SIM 3: variance of $i(t)$, $N={N_vertices_in_GC_3}$"
# )

# plt.axhline(0.0, linestyle=":", linewidth=1)

# plt.xlabel(r"$t$")
# plt.ylabel(r"simulation variance")
# plt.title(r"Simulation variance comparison\\ THEY DO NOT START AT THE SAME INFECTION PROBABILITY - thus the later peak")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()

# maxv1 = np.max(var_i_1)
# maxv2 = np.max(var_i_2)
# maxv3 = np.max(var_i_3)

# sqrtNratio2to3 = np.sqrt(N_vertices_in_GC_2/N_vertices_in_GC_3)
# sqrtNratio1to3 = np.sqrt(N_vertices_in_GC_1/N_vertices_in_GC_3)
# sqrtNratio1to2 = np.sqrt(N_vertices_in_GC_1/N_vertices_in_GC_2)

# print(f"N_vertices_in_GC_3 = {N_vertices_in_GC_3}, max var_i_3 =", maxv3)
# print(f"N_vertices_in_GC_2 = {N_vertices_in_GC_2}, max var_i_2 =", maxv2)
# print(f"N_vertices_in_GC_1 = {N_vertices_in_GC_1}, max var_i_1 =", maxv1)

# print(f"max_var_i_3/max var_i_2 = {maxv3/maxv2} vs sqrt(N_vertices_in_GC_2/N_vertices_in_GC_3) = {sqrtNratio2to3}")
# print(f"max_var_i_3/max var_i_1 = {maxv3/maxv1} vs sqrt(N_vertices_in_GC_1/N_vertices_in_GC_3) = {sqrtNratio1to3}")
# print(f"max_var_i_2/max var_i_1 = {maxv2/maxv1} vs sqrt(N_vertices_in_GC_1/N_vertices_in_GC_2) = {sqrtNratio1to2}")



# # ============================================================
# # paths & settings
# # ============================================================

# beta = 1.0

# base_dir_4 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602162753/N1000_k5"

# curves_dir_4 = Path(f"{base_dir_4}/Curves")
# graphs_dir_4 = Path(f"{base_dir_4}/Graphs")

# instance_number_4 = 0
# N_processes_4 = 1000

# filename_tag_4 = "SIsimUNDIRECTED20260602162753"

# # this is the global cutoff used in simulation
# Kmax = 20

# t_max_4 = 4


# # ============================================================
# # loading s_{k,m} and i_{k,m}
# # ============================================================

# files_curves_4 = sorted(curves_dir_4.glob("curves_instanceNo*.npz"))

# files_curves_4 = [f for f in files_curves_4 if filename_tag_4 in f.name]

# matches = []

# for f in files_curves_4:
#     d = np.load(f)

#     inst = int(d["instance_number"])
#     nproc = int(d["N_processes"])

#     if inst == instance_number_4 and nproc == N_processes_4:
#         matches.append(f)

# if len(matches) == 0:
#     raise RuntimeError(
#         f"No file found for instance_number={instance_number_4}, "
#         f"N_processes={N_processes_4}, filename_tag='{filename_tag_4}'"
#     )

# if len(matches) > 1:
#     print("Warning: multiple matching files found. Using the first one:")
#     for f in matches:
#         print("   ", f)

# f = matches[0]
# d = np.load(f)

# # -------------------------------
# # robust key reader
# # handles both var_s_4km and var_Skm style names
# # -------------------------------
# def get_key(*possible_keys):
#     for key in possible_keys:
#         if key in d.files:
#             return d[key]
#     raise KeyError(f"None of these keys found: {possible_keys}")

# time_grid_4 = d["time_grid"]
# plot_mask_4 = time_grid_4 <= t_max_4

# mean_fractions_4 = d["mean_fractions"]
# var_fractions_4 = d["var_fractions"]

# mean_skm_4 = d["mean_skm"]
# mean_ikm_4 = d["mean_ikm"]

# var_s_4km_4 = get_key("var_skm", "var_Skm")
# var_i_4km_4 = get_key("var_ikm", "var_Ikm")

# # -------------------------------
# # extract s(t), i(t)
# # assumes SI model:
# # state 0 = S
# # state 1 = I
# # -------------------------------
# s = mean_fractions_4[:, 0]
# i = mean_fractions_4[:, 1]

# var_s_4 = var_fractions_4[:, 0]
# var_i_4 = var_fractions_4[:, 1]

# plt.figure(figsize=(8, 5))


# plt.plot(
#     time_grid_4[plot_mask_4],
#     s[plot_mask_4],
#     label=r" $s(t)$",
#     linestyle="--",
#     linewidth=2
# )



# plt.xlabel(r"$t$")
# plt.ylabel(r"s")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()





# plt.figure(figsize=(8, 5))




# plt.plot(
#     time_grid_4[plot_mask_4],
#     var_s_4[plot_mask_4],
#     label=r"variance of $s(t)$",
#     linestyle="--",
#     linewidth=2
# )

# plt.xlabel(r"$t$")
# plt.ylabel(r"variance")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


# ============================================================
# paths & settings
# ============================================================

beta = 1.0

base_dir_5 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602160133Sebastian/SIsimUNDIRECTED20260602160133/N1000_k5"

curves_dir_5 = Path(f"{base_dir_5}/Curves")
graphs_dir_5 = Path(f"{base_dir_5}/Graphs")

instance_number_5 = 0
N_processes_5 = 1000

filename_tag_5 = "SIsimUNDIRECTED20260602160133"

# this is the global cutoff used in simulation
Kmax = 20

t_max_5 = 4


# ============================================================
# loading s_{k,m} and i_{k,m}
# ============================================================

files_curves_5 = sorted(curves_dir_5.glob("curves_instanceNo*.npz"))

files_curves_5 = [f for f in files_curves_5 if filename_tag_5 in f.name]

matches = []

for f in files_curves_5:
    d = np.load(f)

    inst = int(d["instance_number"])
    nproc = int(d["N_processes"])

    if inst == instance_number_5 and nproc == N_processes_5:
        matches.append(f)

if len(matches) == 0:
    raise RuntimeError(
        f"No file found for instance_number={instance_number_5}, "
        f"N_processes={N_processes_5}, filename_tag='{filename_tag_5}'"
    )

if len(matches) > 1:
    print("Warning: multiple matching files found. Using the first one:")
    for f in matches:
        print("   ", f)

f = matches[0]
d = np.load(f)

# -------------------------------
# robust key reader
# handles both var_s_5km and var_Skm style names
# -------------------------------
def get_key(*possible_keys):
    for key in possible_keys:
        if key in d.files:
            return d[key]
    raise KeyError(f"None of these keys found: {possible_keys}")

time_grid_5 = d["time_grid"]
plot_mask_5 = time_grid_5 <= t_max_5

mean_fractions_5 = d["mean_fractions"]
var_fractions_5 = d["var_fractions"]

mean_skm_5 = d["mean_skm"]
mean_ikm_5 = d["mean_ikm"]

var_s_5km_5 = get_key("var_skm", "var_Skm")
var_i_5km_5 = get_key("var_ikm", "var_Ikm")

# -------------------------------
# extract s(t), i(t)
# assumes SI model:
# state 0 = S
# state 1 = I
# -------------------------------
s = mean_fractions_5[:, 0]
i = mean_fractions_5[:, 1]

var_s_5 = var_fractions_5[:, 0]
var_i_5 = var_fractions_5[:, 1]

plt.figure(figsize=(8, 5))


plt.plot(
    time_grid_5[plot_mask_5],
    s[plot_mask_5],
    label=r" $s(t)$",
    linestyle="--",
    linewidth=2
)



plt.xlabel(r"$t$")
plt.ylabel(r"s")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()





plt.figure(figsize=(8, 5))




plt.plot(
    time_grid_5[plot_mask_5],
    var_s_5[plot_mask_5],
    label=r"variance of $s(t)$",
    linestyle="--",
    linewidth=2
)

plt.xlabel(r"$t$")
plt.ylabel(r"variance")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

