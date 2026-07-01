import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from calculator import *

# ============================================================
# paths & settings
# ============================================================

beta_1 = 1.0

base_dir_1 = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260603063452/N10000_k5"

curves_dir_1 = Path(f"{base_dir_1}/Curves")
graphs_dir_1 = Path(f"{base_dir_1}/Graphs")

instance_number_1 = 0
N_processes_1 = 10000

filename_tag_1 = "SIsimUNDIRECTED20260603063452"

# this is the global cutoff used in simulation
Kmax = 20

t_max_1 = 4


# ============================================================
# load graph
# ============================================================

files_graphs_1 = sorted(graphs_dir_1.glob("graph*.npz"))
files_graphs_1 = [f for f in files_graphs_1 if filename_tag_1 in f.name]

if len(files_graphs_1) == 0:
    raise RuntimeError(
        f"No graph file found for filename_tag='{filename_tag_1}'"
    )

f_graph_1 = files_graphs_1[instance_number_1]
d_graph_1 = np.load(f_graph_1)

print("Loaded graph:", f_graph_1)
#print("Graph keys:", d_graph_1.files)

N_vertices_in_GC_1 = int(d_graph_1["N_vertices_in_LCC"])
v1_1 = np.asarray(d_graph_1["v1_sorted"], dtype=np.int32)
v2_1 = np.asarray(d_graph_1["v2_sorted_by_v1"], dtype=np.int32)

k_values_1 = np.arange(Kmax + 1, dtype=np.int32)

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

N_vertices_in_GC__from_curves_1 = int(d["N_vertices_in_LCC"])

if N_vertices_in_GC__from_curves_1 != N_vertices_in_GC_1:
    print(
        f"Warning: N_vertices_in_GC from curves ({N_vertices_in_GC__from_curves_1}) "
        f"does not match N_vertices_in_GC from graph ({N_vertices_in_GC_1}). "
        f"Using the value from the graph."
    )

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
s_1 = mean_fractions_1[:, 0]
i_1 = mean_fractions_1[:, 1]

S_1 = s_1 * N_vertices_in_GC_1
I_1 = i_1 * N_vertices_in_GC_1

var_s_1 = var_fractions_1[:, 0]
var_i_1 = var_fractions_1[:, 1]

var_S_1 = var_s_1 * N_vertices_in_GC_1**2
var_I_1 = var_i_1 * N_vertices_in_GC_1**2

# ============================================================
# numerical derivatives of mean and variance
# ============================================================

dS_dt_sim_1 = np.gradient(S_1, time_grid_1)
dI_dt_sim_1 = np.gradient(I_1, time_grid_1)

dVarS_dt_sim_1 = np.gradient(var_S_1, time_grid_1)
dVarI_dt_sim_1 = np.gradient(var_I_1, time_grid_1)

# ============================================================
# ============================================================
# ============================================================
# still using only simulation values but plugging them into closures
# ============================================================
# ============================================================
# ============================================================

# ============================================================
# defining functions
# ============================================================

def calculate_deg(N_vertices, v1, v2):
    """
    Degree vector for a simple undirected graph stored as edge lists v1, v2.

    v1[e] -- v2[e] is one undirected edge.
    """

    deg = np.zeros(N_vertices, dtype=np.int32)

    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    return deg

def calculate_Ekk_upper_triangular(deg, v1, v2, k_values):
    """
    Count edges by endpoint degrees.

    Ekk[i, j] stores the number of edges between degree k_values[i]
    and degree k_values[j], using upper-triangular storage only.
    """

    k_values = np.asarray(k_values)
    k_to_idx = {int(k): i for i, k in enumerate(k_values)}

    Ekk = np.zeros((len(k_values), len(k_values)), dtype=np.float64)

    d1 = deg[v1]
    d2 = deg[v2]

    for a, b in zip(d1, d2):
        a = int(a)
        b = int(b)

        if a not in k_to_idx or b not in k_to_idx:
            continue

        k_low = min(a, b)
        k_high = max(a, b)

        ia = k_to_idx[k_low]
        ib = k_to_idx[k_high]

        Ekk[ia, ib] += 1.0

    return Ekk

# ============================================================
# calculating
# ============================================================


deg_1 = calculate_deg(N_vertices_in_GC_1, v1_1, v2_1)

k_values_1 = np.unique(deg_1).astype(np.int32)

print("k_values_1:", k_values_1)

Ekk_1 = calculate_Ekk_upper_triangular(deg_1, v1_1, v2_1, k_values_1)
Ekk_sum_1 = Ekk_1.sum()
print("Ekk.sum():", Ekk_sum_1)

total_edges_1 = len(v1_1)
print("total_edges - Ekk.sum():", total_edges_1 - Ekk_sum_1, " (should be 0)")


n_k_1 = np.bincount(deg_1.astype(int), minlength=Kmax + 1)

Pk_1 = n_k_1 / N_vertices_in_GC_1

# ============================================================
# simulation parameter text for plots
# ============================================================

mean_k_1 = 2.0 * total_edges_1 / N_vertices_in_GC_1

simulation_parameters_text_1 = (
    rf"filename_tag={filename_tag_1}"
    rf" | instance={instance_number_1}"
    rf" | N_processes={N_processes_1}"
    rf" | N_GC={N_vertices_in_GC_1}"
    rf" | <k>={mean_k_1:.4g}"
    rf" | beta={beta_1}"
    rf" | lambda = 5" #CHANGE
    rf" | K_min = 3" #CHANGE
    rf" | K_max = {Kmax}"
    #rf" | Kmax={Kmax}"
    #rf" | t_max={t_max_1}"
)

def finish_plot_with_simulation_parameters_1():
    plt.figtext(
        0.5,
        0.01,
        simulation_parameters_text_1,
        ha="center",
        va="bottom",
        fontsize=8,
        wrap=True
    )

    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    plt.show()

# ============================================================
# phi_S_m_if_k and phi_I_m_if_k
#
# phi_S_m_if_k[t,k,m] = P(S and m infected neighbors | degree k)
# phi_I_m_if_k[t,k,m] = P(I and m infected neighbors | degree k)
# ============================================================

phi_S_m_if_k_1 = np.zeros_like(mean_skm_1, dtype=float)
phi_I_m_if_k_1 = np.zeros_like(mean_ikm_1, dtype=float)

np.divide(
    mean_skm_1,
    Pk_1[None, :, None],
    out=phi_S_m_if_k_1,
    where=(Pk_1[None, :, None] > 0)
)

np.divide(
    mean_ikm_1,
    Pk_1[None, :, None],
    out=phi_I_m_if_k_1,
    where=(Pk_1[None, :, None] > 0)
)

# sum over m to check normalization
phi_sum_over_m_1 = np.sum(
    phi_S_m_if_k_1 + phi_I_m_if_k_1,
    axis=2
)

# compare to 1 only for degree classes that actually exist
phi_normalization_error_1 = np.abs(phi_sum_over_m_1[:, k_values_1] - 1.0)

print(
    "max abs(sum_m(phi_S_m_if_k + phi_I_m_if_k) - 1):",
    np.max(phi_normalization_error_1)
)

# ============================================================
# m and k grids
# ============================================================

k_values_full_1 = np.arange(phi_S_m_if_k_1.shape[1], dtype=float)
m_values_1 = np.arange(phi_S_m_if_k_1.shape[2], dtype=float)


k_grid_1 = k_values_full_1[None, :, None]
m_grid_1 = m_values_1[None, None, :]


mbar_grid_1 = k_grid_1 - m_grid_1   # susceptible neighbors

# defensive: invalid m > k slots should be zero anyway, but avoid negative factors
mbar_grid_1 = np.where(mbar_grid_1 >= 0, mbar_grid_1, 0.0)

# ============================================================
# SI_1 = sum_k sum_m n_k phi_S_m_if_k * m
# once-counted SI edges, counted from susceptible side
# ============================================================

SI_1 = np.sum(
    n_k_1[None, :, None]
    * phi_S_m_if_k_1
    * m_grid_1,
    axis=(1, 2)
)

# ============================================================
# SS_1 = 1/2 sum_k sum_m n_k phi_S_m_if_k * (k - m)
# once-counted SS edges
# ============================================================

SS_1 = 0.5 * np.sum(
    n_k_1[None, :, None]
    * phi_S_m_if_k_1
    * mbar_grid_1,
    axis=(1, 2)
)

# ============================================================
# II_1 = 1/2 sum_k sum_m n_k phi_I_m_if_k * m
# once-counted II edges
# ============================================================

II_1 = 0.5 * np.sum(
    n_k_1[None, :, None]
    * phi_I_m_if_k_1
    * m_grid_1,
    axis=(1, 2)
)

# ============================================================
# check edge count consistency
# SS + SI + II should equal total_edges_1 at every time
# ============================================================

edge_count_error_1 = np.abs(SS_1 + SI_1 + II_1 - total_edges_1)

print(
    "max abs(SS + SI + II - total_edges)/total_edges:",
    np.max(edge_count_error_1)/total_edges_1
)

# ============================================================
# centered wedges from phi_S_m_if_k and phi_I_m_if_k
#
# ============================================================

# binom(k-m, 2)
binom_mbar_2_grid_1 = np.where(
    mbar_grid_1 >= 2,
    mbar_grid_1 * (mbar_grid_1 - 1.0) / 2.0,
    0.0
)

# binom(m, 2)
binom_m_2_grid_1 = np.where(
    m_grid_1 >= 2,
    m_grid_1 * (m_grid_1 - 1.0) / 2.0,
    0.0
)

# m * (k-m)
m_mbar_grid_1 = m_grid_1 * mbar_grid_1

# ============================================================
# S-centered wedges
# ============================================================

# S-S-S wedges: susceptible center, two susceptible neighbors
SSS_1 = np.sum(
    n_k_1[None, :, None]
    * phi_S_m_if_k_1
    * binom_mbar_2_grid_1,
    axis=(1, 2)
)

# S-S-I wedges: susceptible center, one susceptible and one infected neighbor
SSI_1 = np.sum(
    n_k_1[None, :, None]
    * phi_S_m_if_k_1
    * m_mbar_grid_1,
    axis=(1, 2)
)

# I-S-I wedges: susceptible center, two infected neighbors
ISI_1 = np.sum(
    n_k_1[None, :, None]
    * phi_S_m_if_k_1
    * binom_m_2_grid_1,
    axis=(1, 2)
)

# ============================================================
# I-centered wedges
# ============================================================

# S-I-S wedges: infected center, two susceptible neighbors
SIS_1 = np.sum(
    n_k_1[None, :, None]
    * phi_I_m_if_k_1
    * binom_mbar_2_grid_1,
    axis=(1, 2)
)

# S-I-I wedges: infected center, one susceptible and one infected neighbor
SII_1 = np.sum(
    n_k_1[None, :, None]
    * phi_I_m_if_k_1
    * m_mbar_grid_1,
    axis=(1, 2)
)

# I-I-I wedges: infected center, two infected neighbors
III_1 = np.sum(
    n_k_1[None, :, None]
    * phi_I_m_if_k_1
    * binom_m_2_grid_1,
    axis=(1, 2)
)

# ============================================================
# total centered wedges in the graph
# sum_k n_k binom(k, 2)
# ============================================================

total_wedges_1 = np.sum(
    n_k_1 * (np.arange(len(n_k_1)) * (np.arange(len(n_k_1)) - 1) / 2.0)
)

wedges_sum_1 = SSS_1 + SSI_1 + ISI_1 + SIS_1 + SII_1 + III_1

print(
    "max abs(SSS + SSI + ISI + SIS + SII + III - total_wedges)/total_wedges:",
    np.max(np.abs(wedges_sum_1 - total_wedges_1)) / total_wedges_1
)


# ============================================================
# count triangles in the graph
# ============================================================

def count_triangles_edge_list(N_vertices, v1, v2):
    """
    Count triangles in a simple undirected graph.

    Returns the number of unique triangles, counted once as u < v < w.
    """

    neigh = [set() for _ in range(N_vertices)]

    for a, b in zip(v1, v2):
        a = int(a)
        b = int(b)

        if a == b:
            continue

        neigh[a].add(b)
        neigh[b].add(a)

    triangles = 0

    for u in range(N_vertices):
        Nu_greater = {v for v in neigh[u] if v > u}

        for v in Nu_greater:
            common = Nu_greater.intersection(neigh[v])

            for w in common:
                if w > v:
                    triangles += 1

    return triangles

triangles_1 = count_triangles_edge_list(
    N_vertices=N_vertices_in_GC_1,
    v1=v1_1,
    v2=v2_1
)

print("number of triangles:", triangles_1)

total_wedges_1 = np.sum(
    n_k_1 * (np.arange(len(n_k_1)) * (np.arange(len(n_k_1)) - 1) / 2.0)
)

print("total wedges:", total_wedges_1)
print("triangles / total_wedges:", triangles_1 / total_wedges_1)


# ============================================================
# ============================================================
# plots
# ============================================================
# ============================================================


# ============================================================
# plot means
# ============================================================

plt.figure(figsize=(8, 5))


plt.plot(
    time_grid_1[plot_mask_1],
    S_1[plot_mask_1],
    label=r" $S(t)=N_{\mathrm{GC}} s(t)$",
    linestyle="--",
    linewidth=2
)

plt.xlabel(r"$t$")
plt.ylabel(r"S=N_{\mathrm{GC}} s$")
plt.legend()
plt.grid(True, alpha=0.3)
finish_plot_with_simulation_parameters_1()

# ============================================================
# plot vars
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_1[plot_mask_1],
    label=r"variance of $S(t)=N_{\mathrm{GC}} s(t)$",
    linestyle="--",
    linewidth=2
)

plt.xlabel(r"$t$")
plt.ylabel(r"variance")
plt.legend()
plt.grid(True, alpha=0.3)
finish_plot_with_simulation_parameters_1()

# ============================================================
# plot derivative of means from simulations and analytics
# ============================================================

rhs_dS_dt_1 = -beta_1 * SI_1

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    dS_dt_sim_1[plot_mask_1],
    linewidth=2,
    label=r"$dS/dt$ simulation"
)

plt.plot(
    time_grid_1[plot_mask_1],
    rhs_dS_dt_1[plot_mask_1],
    linewidth=2,
    linestyle="--",
    label=r"$-\beta[SI]$"
)

plt.axhline(0.0, linestyle=":", linewidth=1)

plt.xlabel(r"$t$")
plt.ylabel(r"derivative of mean from simulations")
plt.title(r"Derivative of mean counts from simulations")
plt.legend()
plt.grid(True, alpha=0.3)
finish_plot_with_simulation_parameters_1()

# ============================================================
# relative error helper
#
# error = abs(sim - rhs) / max(abs(rhs))
# ============================================================

def print_relative_error(sim, rhs, time_grid, label):
    error = sim - rhs

    rhs_scale = np.max(np.abs(rhs))

    relative_error = np.abs(error) / rhs_scale

    max_relative_error = np.max(relative_error)

    idx_max = np.argmax(relative_error)

    print(
        f"{label}, error defined as max[abs(sim - rhs) / max(abs(rhs))]:",
        max_relative_error
    )

    print("time of max relative error:", time_grid[idx_max])

    return relative_error

# ============================================================
# relative error: dS/dt simulation vs -beta * SI
#
# error = abs(sim - rhs) / max(abs(rhs)) 
# ============================================================

print_relative_error(dS_dt_sim_1, rhs_dS_dt_1, time_grid_1, "dS/dt simulation vs -beta * SI")

# ============================================================
# numerical integral of -beta * [SI]
#
# S_integrated(t) = S(0) - integral_0^t beta * [SI](u) du
# ============================================================

rhs_dS_dt_1 = -beta_1 * SI_1

dt_1 = np.diff(time_grid_1)

integral_rhs_dS_dt_1 = np.zeros_like(rhs_dS_dt_1)

integral_rhs_dS_dt_1[1:] = np.cumsum(
    0.5
    * (rhs_dS_dt_1[1:] + rhs_dS_dt_1[:-1])
    * dt_1
)

S_integrated_from_SI_1 = S_1[0] + integral_rhs_dS_dt_1

# ============================================================
# compare S(t) to S(0) + integral -beta[SI] dt
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    S_1[plot_mask_1],
    linewidth=2,
    label=r"$S(t)$ simulation"
)

plt.plot(
    time_grid_1[plot_mask_1],
    S_integrated_from_SI_1[plot_mask_1],
    linewidth=2,
    linestyle="--",
    label=r"$S(0)- \int_0^t \beta[SI](u)\,du$"
)

plt.xlabel(r"$t$")
plt.ylabel(r"$S$")
plt.title(r"Mean $S(t)$ vs integrated $-\beta[SI]$")
plt.legend()
plt.grid(True, alpha=0.3)
finish_plot_with_simulation_parameters_1()

# ============================================================
# relative error: S simulation vs integral of -beta * SI
#
# error = abs(sim - rhs) / max(abs(rhs)) 
# ============================================================

print_relative_error(S_1, S_integrated_from_SI_1, time_grid_1, "S simulation vs integral of -beta * SI")

# ============================================================
# <S[SI]> without triangles: counting
# ============================================================

E_of_S_SI_LOCAL_no_triangles_1 = SI_1 + 2* SIS_1 + SSI_1

# ============================================================
# ============================================================
# ============================================================
# <S> <[SI]> without triangles: closures
# ============================================================
# ============================================================
# ============================================================

# ============================================================
# Closure 2 (à la Vinko)
# ============================================================

# phi(S|k) = sum_m phi(S,m|k)
phi_S_if_k_1 = np.sum(
    phi_S_m_if_k_1,
    axis=2
)

# phi(S) = <S>/N
phi_S_total_1 = S_1 / N_vertices_in_GC_1

# IS_k = sum_m n_k * m * phi(S,m|k)
IS_k_1 = np.sum(
    n_k_1[None, :, None]
    * m_grid_1
    * phi_S_m_if_k_1,
    axis=2
)

# SI_k = sum_m n_k * (k-m) * phi(I,m|k)
SI_k_1 = np.sum(
    n_k_1[None, :, None]
    * mbar_grid_1
    * phi_I_m_if_k_1,
    axis=2
)

# degree factor k - 1, max(k - 1, 0)
k_minus_1_grid_1 = np.maximum(
    k_values_full_1[None, :] - 1.0,
    0.0
)

# first term:
# sum_k1 [sum_m1 n_k1 m1 phi(S,m1|k1)] phi(S|k1)
closure_2_term_1_1 = np.sum(
    IS_k_1 * phi_S_if_k_1,
    axis=1
)

# second term:
# sum_k2 [sum_m2 n_k2 (k2-m2) phi(I,m2|k2)] phi(S|k2)
closure_2_term_2_1 = np.sum(
    SI_k_1 * phi_S_if_k_1,
    axis=1
)


# third term:
# sum_k1 [sum_m1 n_k1 m1 phi(S,m1|k1)] (k1-1) phi(S)
closure_2_term_3_1 = (
    np.sum(
        IS_k_1 * k_minus_1_grid_1,
        axis=1
    )
    * phi_S_total_1
)

# fourth term:
# sum_k2 [sum_m2 n_k2 (k2-m2) phi(I,m2|k2)] (k2-1) phi(S)
closure_2_term_4_1 = (
    np.sum(
        SI_k_1 * k_minus_1_grid_1,
        axis=1
    )
    * phi_S_total_1
)

# full local closure 2 expression
E_of_S_E_of_SI_LOCAL_no_triangles_closure_2_1 = (
    closure_2_term_1_1
    + closure_2_term_2_1
    + closure_2_term_3_1
    + closure_2_term_4_1
)

# ============================================================
# ============================================================
# ============================================================
# dVar(S)/dt without triangles: closures
# ============================================================
# ============================================================
# ============================================================

dVarS_dt_no_triangles_closure_2_1 = (
    beta_1 * SI_1-2*beta_1*(E_of_S_SI_LOCAL_no_triangles_1 - E_of_S_E_of_SI_LOCAL_no_triangles_closure_2_1)
)

# ============================================================
# integral of closure 2 dVar(S)/dt
#
# Var_closure_2(t) = Var(S)(0) + integral_0^t dVar_closure_2(u)/du du
# ============================================================

# ============================================================
# numerical integral of closure 2 dVar(S)/dt
#
# VarS_integrated(t) = VarS(0) + integral_0^t dVarS_dt_closure_2(u) du
# ============================================================

dt_1 = np.diff(time_grid_1)

integral_dVarS_dt_closure_2_1 = np.zeros_like(dVarS_dt_no_triangles_closure_2_1)

integral_dVarS_dt_closure_2_1[1:] = np.cumsum(
    0.5
    * (
        dVarS_dt_no_triangles_closure_2_1[1:]
        + dVarS_dt_no_triangles_closure_2_1[:-1]
    )
    * dt_1
)

var_S_integrated_from_closure_2_1 = var_S_1[0] + integral_dVarS_dt_closure_2_1


# ============================================================
# relative error: Var(S) simulation vs integral of var_S_integrated_from_closure_2_1
#
# error = abs(sim - rhs) / max(abs(rhs)) 
# ============================================================

print_relative_error(var_S_1, var_S_integrated_from_closure_2_1, time_grid_1, "Var(S) simulation vs integrated closure 2 derivative")

# ============================================================
# ============================================================
# ============================================================
# Closure 1 (extended degree-based)
# ============================================================
# ============================================================
# ============================================================

# phi(S|k) = sum_m phi(S,m|k)
phi_S_if_k_1 = np.sum(
    phi_S_m_if_k_1,
    axis=2
)

phi_S_degree_weighted_1 = np.sum(
    n_k_1[None, :]
    * k_values_full_1[None, :]
    * phi_S_if_k_1,
    axis=1
) / (2.0 * total_edges_1)

# ============================================================
# local product terms
# ============================================================

# term 1:
# sum_k1 IS_k1 * phi(S|k1)
local_product_term_1_1 = np.sum(
    IS_k_1 * phi_S_if_k_1,
    axis=1
)

# term 2:
# sum_k2 SI_k2 * phi(S|k2)
local_product_term_2_1 = np.sum(
    SI_k_1 * phi_S_if_k_1,
    axis=1
)

# term 3:
# sum_k1 IS_k1 * (k1 - 1) * sum_k n_k k/(N<k>) phi(S|k)
local_product_term_3_1 = (
    np.sum(
        IS_k_1 * k_minus_1_grid_1,
        axis=1
    )
    * phi_S_degree_weighted_1
)

# term 4:
# sum_k2 SI_k2 * (k2 - 1) * sum_k n_k k/(N<k>) phi(S|k)
local_product_term_4_1 = (
    np.sum(
        SI_k_1 * k_minus_1_grid_1,
        axis=1
    )
    * phi_S_degree_weighted_1
)

# full simplified local product
E_of_S_E_of_SI_LOCAL_no_triangles_closure_1_1 = (
    local_product_term_1_1
    + local_product_term_2_1
    + local_product_term_3_1
    + local_product_term_4_1
)

# ============================================================
# dVar(S)/dt closure 1, no triangles
# ============================================================

dVarS_dt_no_triangles_closure_1_1 = (
    2.0 * beta_1 * E_of_S_E_of_SI_LOCAL_no_triangles_closure_1_1
    - beta_1 * SI_1
    - 4.0 * beta_1 * SIS_1
    - 2.0 * beta_1 * SSI_1
)

# ============================================================
# plot all three dVar(S)/dt curves:
# simulation vs closure 1 vs closure 2
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_sim_1[plot_mask_1],
    linewidth=2,
    label=r"$d\mathrm{Var}(S)/dt$ simulation"
)

plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_no_triangles_closure_1_1[plot_mask_1],
    linewidth=2,
    linestyle="--",
    label=r"$d\mathrm{Var}(S)/dt$ closure 1, no triangles"
)

plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_no_triangles_closure_2_1[plot_mask_1],
    linewidth=2,
    linestyle=":",
    label=r"$d\mathrm{Var}(S)/dt$ closure 2, no triangles"
)

plt.axhline(0.0, linestyle="-.", linewidth=1)

plt.xlabel(r"$t$")
plt.ylabel(r"$d\mathrm{Var}(S)/dt$")
plt.title(r"Variance derivative: simulation vs closure 1 vs closure 2")
plt.legend()
plt.grid(True, alpha=0.3)

finish_plot_with_simulation_parameters_1()

# ============================================================
# numerical integral of closure 1 and closure 2 dVar(S)/dt
#
# VarS_integrated(t) = VarS(0) + integral_0^t dVarS_dt_closure(u) du
# ============================================================

dt_1 = np.diff(time_grid_1)

# -------------------------------
# closure 1 integral
# -------------------------------
integral_dVarS_dt_closure_1_1 = np.zeros_like(dVarS_dt_no_triangles_closure_1_1)

integral_dVarS_dt_closure_1_1[1:] = np.cumsum(
    0.5
    * (
        dVarS_dt_no_triangles_closure_1_1[1:]
        + dVarS_dt_no_triangles_closure_1_1[:-1]
    )
    * dt_1
)

var_S_integrated_from_closure_1_1 = (
    var_S_1[0] + integral_dVarS_dt_closure_1_1
)

# -------------------------------
# closure 2 integral
# -------------------------------
integral_dVarS_dt_closure_2_1 = np.zeros_like(dVarS_dt_no_triangles_closure_2_1)

integral_dVarS_dt_closure_2_1[1:] = np.cumsum(
    0.5
    * (
        dVarS_dt_no_triangles_closure_2_1[1:]
        + dVarS_dt_no_triangles_closure_2_1[:-1]
    )
    * dt_1
)

var_S_integrated_from_closure_2_1 = (
    var_S_1[0] + integral_dVarS_dt_closure_2_1
)

# ============================================================
# compare Var(S)(t) to integrated closure 1 and closure 2 derivatives
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_1[plot_mask_1],
    linewidth=2,
    label=r"$\mathrm{Var}(S)(t)$ simulation"
)

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_integrated_from_closure_1_1[plot_mask_1],
    linewidth=2,
    linestyle="--",
    label=r"$\mathrm{Var}(S)(0)+\int_0^t d\mathrm{Var}(S)/dt_{\mathrm{closure\ 1}}\,du$"
)

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_integrated_from_closure_2_1[plot_mask_1],
    linewidth=2,
    linestyle=":",
    label=r"$\mathrm{Var}(S)(0)+\int_0^t d\mathrm{Var}(S)/dt_{\mathrm{closure\ 2}}\,du$"
)

plt.xlabel(r"$t$")
plt.ylabel(r"$\mathrm{Var}(S)$")
plt.title(r"$\mathrm{Var}(S)(t)$ vs integrated closure derivatives")
plt.legend()
plt.grid(True, alpha=0.3)

finish_plot_with_simulation_parameters_1()

# ============================================================
# "static" variance approximation
#
# Var_static(S)
# =
# sum_k n_k phi(S|k) [1 - phi(S|k)]
# + 2 [SS]
# - 2 sum_{k <= k'} E_{kk'} phi(S|k) phi(S|k')
#
# Here Ekk_1 is upper triangular and includes the diagonal.
# ============================================================

# phi(S|k)
phi_S_if_k_1 = np.sum(
    phi_S_m_if_k_1,
    axis=2
)

# ------------------------------------------------------------
# node/Bernoulli contribution:
# sum_k n_k phi(S|k) [1 - phi(S|k)]
# ------------------------------------------------------------

static_var_node_term_1 = np.sum(
    n_k_1[None, :]
    * phi_S_if_k_1
    * (1.0 - phi_S_if_k_1),
    axis=1
)

# ------------------------------------------------------------
# edge independence reference:
# sum_{k <= k'} E_{kk'} phi(S|k) phi(S|k')
#
# IMPORTANT:
# Ekk_1 is indexed by k_values_1, not by the full 0,...,Kmax axis.
# ------------------------------------------------------------

phi_S_existing_degrees_1 = phi_S_if_k_1[:, k_values_1]

static_SS_independent_degree_reference_1 = np.sum(
    Ekk_1[None, :, :]
    * phi_S_existing_degrees_1[:, :, None]
    * phi_S_existing_degrees_1[:, None, :],
    axis=(1, 2)
)

# ------------------------------------------------------------
# edge covariance contribution:
# 2 * (observed expected SS edges - degree-independent expected SS edges)
# ------------------------------------------------------------

static_var_edge_term_1 = (
    2.0 * SS_1
    - 2.0 * static_SS_independent_degree_reference_1
)

# ------------------------------------------------------------
# full static variance approximation
# ------------------------------------------------------------

var_stat_1 = (
    static_var_node_term_1
    + static_var_edge_term_1
)

# ============================================================
# Plot simulation variance, integrated closures, and static variance
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_1[plot_mask_1],
    linewidth=2,
    label=r"$\mathrm{Var}(S)(t)$ simulation"
)

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_integrated_from_closure_1_1[plot_mask_1],
    linewidth=2,
    linestyle="--",
    label=r"integrated closure 1"
)

plt.plot(
    time_grid_1[plot_mask_1],
    var_S_integrated_from_closure_2_1[plot_mask_1],
    linewidth=2,
    linestyle=":",
    label=r"integrated closure 2"
)

plt.plot(
    time_grid_1[plot_mask_1],
    var_stat_1[plot_mask_1],
    linewidth=2,
    linestyle="-.",
    label=r"static variance approximation"
)

plt.xlabel(r"$t$")
plt.ylabel(r"$\mathrm{Var}(S)$")
plt.title(r"$\mathrm{Var}(S)(t)$: simulation, closures, and static approximation")
plt.legend()
plt.grid(True, alpha=0.3)

finish_plot_with_simulation_parameters_1()