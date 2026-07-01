import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from calculator import *


# ============================================================
# PATHS / SETTINGS
# ============================================================

base_dir_1 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260525165927/N1000_k5"

curves_dir_1 = Path(f"{base_dir_1}/Curves")
graphs_dir_1 = Path(f"{base_dir_1}/Graphs")

instance_number_1 = 0
N_processes_1 = 10000

filename_tag_1 = "SIsimUNDIRECTED20260525165927"

# this is your global cutoff used in simulation
k_max_global = 20

t_max = 4


# ============================================================
# COMPUTE AND PLOT Ekk
# ============================================================

Ekk_1, k_values_1, deg_1, graph_file_1, N_vertices = get_Ekk_one_graph_matching_Skm(
    graphs_dir=graphs_dir_1,
    graph_index=instance_number_1,
    filename_tag=filename_tag_1,
    k_max_global=k_max_global
)

print("Loaded graph file:")
print(graph_file_1)

print("Ekk shape:", Ekk_1.shape)
print("k_values:", k_values_1)
print("max degree in graph:", deg_1.max())
print("total Ekk count:", Ekk_1.sum())


# plot_Ekk_scatter(Ekk_1, k_values=k_values_1, include_zeros=False)



# ====================================================================
# COMPUTE AND PLOT s,i +/- STD AND VARIANCES
# ====================================================================

one_1 = read_one_instance_avec_ikm(
    curves_dir=curves_dir_1,
    instance_number=instance_number_1,
    N_processes=N_processes_1,
    filename_tag=filename_tag_1
)

# s(t), i(t) with mean +/- std
#plot_s_i_with_std(one_1, t_max=t_max)

# variance of s(t), i(t)
#plot_s_i_variance(one_1, t_max=t_max)

# ====================================================================
# CALCULATE s_reolved_by_k(t) AND m_s__resolved_by_k(t) (SAME FOR I) 
# ====================================================================

s_by_k_raw_1 = compute_resolved_by_k_from_km(one_1, kind="s")
i_by_k_raw_1 = compute_resolved_by_k_from_km(one_1, kind="i")

# ====================================================================
# EMPIRICAL DEGREE DISTRIBUTION P(k)
# ====================================================================

Kmax = max(int(deg_1.max()), s_by_k_raw_1.shape[1] - 1)

degree_counts = np.bincount(deg_1.astype(int), minlength=Kmax + 1)
Pk_1 = degree_counts / N_vertices

print("Pk_1 shape:", Pk_1.shape)
print("sum P(k):", Pk_1.sum())

plt.figure(figsize=(8, 5))

plt.plot(
    np.arange(len(Pk_1)),
    Pk_1,
    marker="o",
    linestyle="-",
    label=r"empirical $P(k)$"
)

plt.xlabel(r"$k$")
plt.ylabel(r"$P(k)$")
plt.title(r"Empirical degree distribution $P(k)$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ====================================================================
# CHECK THAT raw s_k(t) + raw i_k(t) MATCHES P(k)
# ====================================================================

si_by_k_raw_1 = s_by_k_raw_1 + i_by_k_raw_1

K = min(si_by_k_raw_1.shape[1], Pk_1.shape[0])

diff_si_Pk = si_by_k_raw_1[:, :K] - Pk_1[None, :K]

print("max abs difference between raw s_k+i_k and P(k):", np.nanmax(np.abs(diff_si_Pk)))


# ====================================================================
# RENORMALIZE: now s_by_k_1 + i_by_k_1 = 1
# ====================================================================

Pk_used_1 = Pk_1[:K]

s_by_k_1 = np.zeros_like(s_by_k_raw_1[:, :K], dtype=float)
i_by_k_1 = np.zeros_like(i_by_k_raw_1[:, :K], dtype=float)




np.divide(
    s_by_k_raw_1[:, :K],
    Pk_used_1[None, :],
    out=s_by_k_1,
    where=(Pk_used_1[None, :] > 0)
)

np.divide(
    i_by_k_raw_1[:, :K],
    Pk_used_1[None, :],
    out=i_by_k_1,
    where=(Pk_used_1[None, :] > 0)
)

print("phi_k(t=0) by k:",s_by_k_1[0,:])
print(s_by_k_1.shape)

print("Pk:", Pk_used_1)


si_by_k_1 = s_by_k_1 + i_by_k_1

print(
    "max abs difference between normalized s_k+i_k and 1:",
    np.nanmax(np.abs(si_by_k_1[:, Pk_used_1 > 0] - 1.0))
)

print("s_by_k_1 shape:", s_by_k_1.shape)
print("i_by_k_1 shape:", i_by_k_1.shape)


m_s_by_k_1 = compute_m_resolved_by_k_from_km(one_1, kind="s")
m_i_by_k_1 = compute_m_resolved_by_k_from_km(one_1, kind="i")

print("m_s_by_k_1 shape:", m_s_by_k_1.shape)
print("m_i_by_k_1 shape:", m_i_by_k_1.shape)

# ====================================================================
# CALCULATE sum_k [s_k(t) * (1 - s_k(t))] / N_vertices
# where s_k(t) = sum_m s(k,m,t)
# ====================================================================

# s_by_k_1  # shape: (time, k), already sum_m s(k,m)

var_s_binomial_resolved_by_k_1 = np.sum(
    s_by_k_raw_1 * (1.0 - s_by_k_1), # the first one is raw as it represents n_k*phi(s|k)/N = P(k)phi(s|k)
    axis=1
) / N_vertices

print("var_s_binomial_resolved_by_k_1 shape:", var_s_binomial_resolved_by_k_1.shape)
print("simulation var_s shape:", one_1["var_s"].shape)

# ====================================================================
# PLOT FORMULA PT1 AGAINST SIMULATION VARIANCE
# ====================================================================
'''
t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)

plt.plot(
    t[mask],
    var_s_binomial_resolved_by_k_1[mask],
    "--",
    label=r"$\sum_k s_k(t)(1-s_k(t))/N$"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"Simulation variance vs $\sum_k s_k(1-s_k)/N$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
'''

# ====================================================================
# PLOT FORMULA PT1
# ====================================================================

t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])


if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_binomial_resolved_by_k_1[mask],
    "--",
    label=r"$\sum_k s_k(t)(1-s_k(t))/N$"
)

plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"LOOK AT ME Simulation variance vs $\sum_k s_k(1-s_k)/N$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])


if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_binomial_resolved_by_k_1[mask],
    "--",
    label=r"$\sum_k s_k(t)(1-s_k(t))/N$"
)



plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"LOOK AT ME Simulation variance vs $\sum_k s_k(1-s_k)/N$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()




if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    s_by_k_1[mask],
    "--",
    label=r"$\varphi_k$"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"this$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ====================================================================
# CALCULATE sum_k E_{k,k} * (sum_m s(k,m))^2
# ====================================================================

# s_by_k_1  # shape: (time, k), where s_k(t) = sum_m s(k,m,t)

Ekk_diag_1 = np.diag(Ekk_1)  # E_{k,k}

# Make sure both arrays use the same number of k values
K = min(s_by_k_1.shape[1], Ekk_diag_1.shape[0])

sum_Ekk_sksq_1 = np.sum(
    Ekk_diag_1[:K][None, :] * s_by_k_1[:, :K]**2,
    axis=1
)

print("sum_Ekk_sksq_1 shape:", sum_Ekk_sksq_1.shape)

# ====================================================================
# CALCULATE sum_{k1} sum_{k2 != k1} E_{k1,k2} s_k1(t) s_k2(t)
# where s_k(t) = sum_m s(k,m,t)
# ====================================================================

# s_by_k_1  # shape: (time, k)

# Ekk_1 is stored upper triangular, so make the full symmetric matrix
Ekk_full_1 = Ekk_1 + Ekk_1.T - 2*np.diag(np.diag(Ekk_1))

# Remove diagonal terms k1 = k2
Ekk_offdiag_1 = Ekk_full_1.copy()
np.fill_diagonal(Ekk_offdiag_1, 0.0)

# Match dimensions
K = min(s_by_k_1.shape[1], Ekk_offdiag_1.shape[0])

sum_Ek1k2_offdiag_sk1sk2_1 = np.einsum(
    "tk,kl,tl->t",
    s_by_k_1[:, :K],
    Ekk_offdiag_1[:K, :K],
    s_by_k_1[:, :K]
)

print("sum_Ek1k2_offdiag_sk1sk2_1 shape:", sum_Ek1k2_offdiag_sk1sk2_1.shape)

# ====================================================================
# For all k1, k2:
# sum_{m1} sum_{m2} (k1-m1)(k2-m2) s(k1,m1) s(k2,m2)
# ====================================================================

K = s_by_k_1.shape[1]
k_vals = np.arange(K, dtype=float)

m_bar_s_by_k_1 = k_vals[None, :] * s_by_k_1 - m_s_by_k_1

theta_closure_B_denom_pt_1_1 = (
    m_bar_s_by_k_1[:, :, None] * m_bar_s_by_k_1[:, None, :]
)

print("theta_closure_B_denom_pt_1_1 shape:", theta_closure_B_denom_pt_1_1.shape)
# ====================================================================
# For all k1, k2:
# sum_{m1} sum_{m2} (k1-m1) m2 i(k1,m1) s(k2,m2)
# ====================================================================


# First factor:
# sum_m1 (k1 - m1) i(k1,m1)
m_bar_i_by_k_1 = k_vals[None, :] * i_by_k_1 - m_i_by_k_1

# Second factor:
# sum_m2 m2 s(k2,m2)
# You already have this as m_s_by_k_1

theta_closure_B_denom_pt_2_1 = (
    m_bar_i_by_k_1[:, :, None] * m_s_by_k_1[:, None, :]
)

print("theta_closure_B_denom_pt_2_1 shape:", theta_closure_B_denom_pt_2_1.shape)

theta_closure_B_denom_pt_3_1 = (
    m_s_by_k_1[:, :, None] * m_bar_i_by_k_1[:, None, :]
)

print("theta_closure_B_denom_pt_3_1 shape:", theta_closure_B_denom_pt_3_1.shape)

# ====================================================================
# For all k1, k2:
# sum_{m1} sum_{m2} m1 i(k1,m1) m2 i(k2,m2)
# ====================================================================

theta_closure_B_denom_pt_4_1 = (
    m_i_by_k_1[:, :, None] * m_i_by_k_1[:, None, :]
)

print("theta_closure_B_denom_pt_4_1 shape:", theta_closure_B_denom_pt_4_1.shape)

# ====================================================================
# For all k1, k2: theta_closure_B_{k1,k2} denominator
# ====================================================================

theta_closure_B_denom_1 = theta_closure_B_denom_pt_1_1 + theta_closure_B_denom_pt_2_1 + theta_closure_B_denom_pt_3_1 + theta_closure_B_denom_pt_4_1

print("theta_closure_B_denom_1 shape:", theta_closure_B_denom_1.shape)

# ====================================================================
# For all k1, k2: theta_closure_B_{k1,k2} numerator
# ====================================================================

theta_closure_B_numerator_1 = theta_closure_B_denom_pt_1_1

print("theta_closure_B_numerator_1 shape:", theta_closure_B_numerator_1.shape)

# ====================================================================
# For all k1, k2:
# theta_closure_B_{k1,k2}(t) = numerator / denominator
# ====================================================================

theta_closure_B_1 = np.full_like(theta_closure_B_numerator_1, np.nan, dtype=float)

np.divide(
    theta_closure_B_numerator_1,
    theta_closure_B_denom_1,
    out=theta_closure_B_1,
    where=(theta_closure_B_denom_1 != 0)
)

print("theta_closure_B_1 shape:", theta_closure_B_1.shape)

# ====================================================================
# Multiply theta_closure_B_{k1,k2}(t) by offdiagonal E_{k1,k2}
# ====================================================================

K = min(theta_closure_B_1.shape[1], Ekk_offdiag_1.shape[0])

Ekk_theta_closure_B_offdiag_1 = (
    theta_closure_B_1[:, :K, :K] * Ekk_offdiag_1[None, :K, :K]
)

print("Ekk_theta_closure_B_offdiag_1 shape:", Ekk_theta_closure_B_offdiag_1.shape)

# ====================================================================
# Diagonal counterpart:
# E_{k,k} * Theta_{k,k}(t)
# ====================================================================

theta_closure_B_diag_1 = np.diagonal(theta_closure_B_1, axis1=1, axis2=2)  # shape: (time, k)


K = min(theta_closure_B_diag_1.shape[1], Ekk_diag_1.shape[0])

Ekk_theta_closure_B_diag_1 = (
    theta_closure_B_diag_1[:, :K] * Ekk_diag_1[None, :K]
)

print("Ekk_theta_closure_B_diag_1 shape:", Ekk_theta_closure_B_diag_1.shape)


# ====================================================================
# Diagonal sum:
# var_sum_diag(t) = sum_k Ekk * Thetakk - sum_k Ekk * sk^2
# ====================================================================

K = min(Ekk_theta_closure_B_diag_1.shape[1], s_by_k_1.shape[1], Ekk_diag_1.shape[0])

var_sum_diag_1 = (
    np.nansum(Ekk_theta_closure_B_diag_1[:, :K], axis=1) # nansum ignores NaN values
    - sum_Ekk_sksq_1
)

print("var_sum_diag_1 shape:", var_sum_diag_1.shape)

# ====================================================================
# Offdiagonal sum:
# var_sum_offdiag(t)
# = sum_{k1} sum_{k2 != k1}
#   [ E_{k1,k2} * Theta_{k1,k2}(t)
#     - E_{k1,k2} * s_k1(t) * s_k2(t) ]
# ====================================================================

var_sum_offdiag_1 = (
    np.nansum(Ekk_theta_closure_B_offdiag_1, axis=(1, 2))
    - sum_Ek1k2_offdiag_sk1sk2_1
)

print("var_sum_offdiag_1 shape:", var_sum_offdiag_1.shape)

var_static_closure_b = var_s_binomial_resolved_by_k_1 + var_sum_diag_1/N_vertices**2 + var_sum_offdiag_1/N_vertices**2

# ====================================================================
# Plot variance with closure B against simulation variance
# ====================================================================

t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)

plt.plot(
    t[mask],
    var_static_closure_b[mask],
    "--",
    label=r"closure B THIS ONE"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"Variance of $s(t)$: simulation vs closure B")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

######################################################################
'''
var_static_closure_b_counting_2 = var_s_binomial_resolved_by_k_1 + var_sum_diag_1/N_vertices**2 + 2.0*var_sum_offdiag_1/N_vertices**2

# ====================================================================
# Plot variance with closure B against simulation variance
# ====================================================================

t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)

plt.plot(
    t[mask],
    var_static_closure_b_counting_2[mask],
    "--",
    label=r"closure B"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"Variance of $s(t)$: simulation vs closure B")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
'''
########################################################################
'''
var_static_closure_b_counting_3 = var_s_binomial_resolved_by_k_1 + var_sum_diag_1/N_vertices**2 + var_sum_offdiag_1/2.0/N_vertices**2

# ====================================================================
# Plot variance with closure B against simulation variance
# ====================================================================

t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)

plt.plot(
    t[mask],
    var_static_closure_b_counting_3[mask],
    "--",
    label=r"closure B"
)

plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"Variance of $s(t)$: simulation vs closure B")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
'''
##########################################################################

sum_k_Ekk_theta_closure_B_diag_1 =  np.nansum(Ekk_theta_closure_B_diag_1[:, :K], axis=1)

sum_k_Ekk_theta_closure_B_offdiag_1 = np.nansum(Ekk_theta_closure_B_offdiag_1, axis=(1, 2))

t = np.asarray(one_1["time_grid"])
var_s_sim_1 = np.asarray(one_1["var_s"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

plt.figure(figsize=(8, 5))

'''
plt.plot(
    t[mask],
    var_s_sim_1[mask],
    label=r"simulation $\mathrm{Var}[s(t)]$"
)'''

plt.plot(
    t[mask],
    sum_k_Ekk_theta_closure_B_diag_1[mask]/N_vertices**2,
    "-.",
    label=r"sum_k_Ekk_theta_closure_B_diag_1, closure B"
)

plt.plot(
    t[mask],
    sum_Ekk_sksq_1[mask]/N_vertices**2,
    "--",
    label=r"sum_Ekk_sksq_1, closure B"
)

plt.plot(
    t[mask],
    sum_k_Ekk_theta_closure_B_offdiag_1[mask]/N_vertices**2,
    ".",
    label=r"sum_k_Ekk_theta_closure_B_offdiag_1, closure B"
)

plt.plot(
    t[mask],
    sum_Ek1k2_offdiag_sk1sk2_1[mask]/N_vertices**2,
    marker = "+",
    label=r"sum_Ek1k2_offdiag_sk1sk2_1, closure B"
)


plt.xlabel("t")
plt.ylabel("variance")
plt.title(r"THIS: Variance of $s(t)$: simulation vs closure B")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ====================================================================
# PLOT s_k(t) + i_k(t) - 1 FOR EACH NONEMPTY k
# ====================================================================

t = np.asarray(one_1["time_grid"])

if t_max is not None:
    mask = t <= t_max
else:
    mask = np.ones_like(t, dtype=bool)

K = min(s_by_k_1.shape[1], i_by_k_1.shape[1], Pk_used_1.shape[0])

si_by_k_1 = s_by_k_1[:, :K] + i_by_k_1[:, :K]
spim1_by_k_1 = si_by_k_1 - 1.0

print("spim1_by_k_1 shape:", spim1_by_k_1.shape)

plt.figure(figsize=(10, 6))

for k in range(K):

    # skip degree classes with no nodes
    if Pk_used_1[k] == 0:
        continue

    plt.plot(
        t[mask],
        spim1_by_k_1[mask, k],
        label=rf"$k={k}$"
    )

plt.xlabel("t")
plt.ylabel(r"$s_k(t) + i_k(t) - 1$")
plt.title(r"$s_k(t) + i_k(t) - 1$ for nonempty degree classes")
plt.legend(ncol=2, fontsize=8)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()



print("k-resolved binom (t=0)", var_s_binomial_resolved_by_k_1[0])
print("simulation (prob. seed, t = 0):",var_s_sim_1[0])
print("difference sim - k-resolved binom (t=0):", var_s_sim_1[0]-var_s_binomial_resolved_by_k_1[0])
print("sim/binom:",var_s_sim_1[0]/var_s_binomial_resolved_by_k_1[0])


print(var_static_closure_b[0])

print("closure B (t=0)", var_static_closure_b[0])
print("simulation (prob. seed, t = 0):",var_s_sim_1[0])
print("difference sim - closure b (t=0):", var_s_sim_1[0]-var_static_closure_b[0])
print("sim/(closure b)):",var_s_sim_1[0]/var_static_closure_b[0])



##############################################################
##############################################################
###################### "CAVITY" CLOSURE ######################
##############################################################
##############################################################


# ====================================================================
# CALCULATE sum_{m=0}^{k-1} s(k,m) AND sum_{m=0}^{k-1} i(k,m)
# ====================================================================

s_by_k_uptokm1_raw_1 = compute_resolved_by_k_uptokm1_from_km(one_1, kind="s")
i_by_k_uptokm1_raw_1 = compute_resolved_by_k_uptokm1_from_km(one_1, kind="i")

print("s_by_k_uptokm1_raw_1 shape:", s_by_k_uptokm1_raw_1.shape)
print("i_by_k_uptokm1_raw_1 shape:", i_by_k_uptokm1_raw_1.shape)

################# normalize by P(k)

K = min(
    s_by_k_uptokm1_raw_1.shape[1],
    i_by_k_uptokm1_raw_1.shape[1],
    Pk_1.shape[0]
)

Pk_used_1 = Pk_1[:K]

s_by_k_uptokm1_1 = np.zeros_like(s_by_k_uptokm1_raw_1[:, :K], dtype=float)
i_by_k_uptokm1_1 = np.zeros_like(i_by_k_uptokm1_raw_1[:, :K], dtype=float)

np.divide(
    s_by_k_uptokm1_raw_1[:, :K],
    Pk_used_1[None, :],
    out=s_by_k_uptokm1_1,
    where=(Pk_used_1[None, :] > 0)
)

np.divide(
    i_by_k_uptokm1_raw_1[:, :K],
    Pk_used_1[None, :],
    out=i_by_k_uptokm1_1,
    where=(Pk_used_1[None, :] > 0)
)

print("s_by_k_uptokm1_1 shape:", s_by_k_uptokm1_1.shape)
print("i_by_k_uptokm1_1 shape:", i_by_k_uptokm1_1.shape)