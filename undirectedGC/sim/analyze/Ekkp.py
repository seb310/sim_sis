from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from Ekkp_calculator import *


# =========================================================
# PARAMETERS
# =========================================================

graph_ID = "GRAPHSONLY_20260525113407"

Nv = "1000"
lam = 5

poisson_kmin = 3
poisson_kmax = 20

graphs_dir = Path(
    f"/home/lnf/Desktop/00_Graphs_Poisson/{graph_ID}/N1000_lambda5_kmin3_kmax20/Graphs"
)


# =========================================================
# READ GRAPH STATISTICS
# =========================================================

res_Ekk = read_Ekk_over_graph_instances(
    graphs_dir=graphs_dir,
    filename_tag="",
    tolerance_LCC=0.03,
    symmetric=True
)

k_values = res_Ekk["k_values"]
mean_Ekk = res_Ekk["mean_Ekk"]
var_Ekk = res_Ekk["var_Ekk"]

mean_Ekk_df = Ekk_to_dataframe(mean_Ekk, k_values)
var_Ekk_df = Ekk_to_dataframe(var_Ekk, k_values)

print("Mean Ekk:")
print(mean_Ekk_df)

print("\nVariance Ekk:")
print(var_Ekk_df)


# =========================================================
# TRUNCATED POISSON P(k)
# =========================================================

def truncated_poisson_pk(k_values, lam=5, kmin=3, kmax=20):
    """
    Return P(k) for the same truncated Poisson distribution used by the graph generator.
    Values outside [kmin, kmax] get probability 0.
    """

    ks = np.arange(kmin, kmax + 1)

    log_fact = np.array([
        np.sum(np.log(np.arange(1, k + 1))) if k > 1 else 0.0
        for k in ks
    ])

    log_p = ks * np.log(lam) - lam - log_fact
    p = np.exp(log_p - log_p.max())
    p = p / p.sum()

    P_dict = dict(zip(ks, p))

    return np.array(
        [P_dict.get(int(k), 0.0) for k in k_values],
        dtype=float
    )


# =========================================================
# THEORETICAL FUNCTION E(k,k')
# =========================================================

def Ekk_theory_function(k, kp, Pk_dict, mean_k, N_eff):
    """
    Theoretical E_{k,k'} as a function of k and k'.
    """

    Pk = Pk_dict.get(int(k), 0.0)
    Pkp = Pk_dict.get(int(kp), 0.0)

    if Pk == 0 or Pkp == 0:
        return 0.0

    x = k * kp / (N_eff * mean_k)

    correction = -np.expm1(-x) / x

    Pkkp = (
        (k * kp * Pk * Pkp)
        / (mean_k ** 2)
        * correction
    )

    return N_eff * mean_k * Pkkp / 2.0

def Ekk_theory_function_Ninf(k, kp, Pk_dict, mean_k, N_eff):
    """
    Alternate theoretical E_{k,k'}:

        E_{k,k'} = (N <k> / 2) * (k P(k) k' P(k')) / <k>^2

    This simplifies to:

        E_{k,k'} = N * k * k' * P(k) * P(k') / (2 <k>)
    """

    Pk = Pk_dict.get(int(k), 0.0)
    Pkp = Pk_dict.get(int(kp), 0.0)

    if Pk == 0 or Pkp == 0:
        return 0.0

    return (
        N_eff
        * k
        * kp
        * Pk
        * Pkp
        / (2.0 * mean_k)
    )


# =========================================================
# BUILD THEORY
# =========================================================

N_eff = np.mean(res_Ekk["N_vertices_in_LCC"])

Pk_array = truncated_poisson_pk(
    k_values,
    lam=lam,
    kmin=poisson_kmin,
    kmax=poisson_kmax
)

Pk_dict = {
    int(k): p
    for k, p in zip(k_values, Pk_array)
}

mean_k = np.sum(k_values * Pk_array)

print("=" * 60)
print("Theory parameters:")
print("N_eff =", N_eff)
print("<k> theory =", mean_k)
print("sum Pk =", Pk_array.sum())
print("=" * 60)


# =========================================================
# BUILD COMPARISON ARRAYS
# =========================================================

x_labels = []
x_pos = []

y_simulations = []
y_errs = []
y_theory = []
y_theory_Ninf = []

counter = 0

for i, ki in enumerate(k_values):
    for j, kj in enumerate(k_values):

        simulations_val = mean_Ekk[i, j]
        simulations_var = var_Ekk[i, j]
        if i == j:
            simulations_val = mean_Ekk[i, j]*2.0
            simulations_var = var_Ekk[i, j]*4.0

        theory_val = Ekk_theory_function(
            k=ki,
            kp=kj,
            Pk_dict=Pk_dict,
            mean_k=mean_k,
            N_eff=N_eff
        )

        theory_val_Ninf = Ekk_theory_function_Ninf(
            k=ki,
            kp=kj,
            Pk_dict=Pk_dict,
            mean_k=mean_k,
            N_eff=N_eff
        )

        x_labels.append(f"({ki},{kj})")
        x_pos.append(counter)

        y_simulations.append(simulations_val)
        y_errs.append(np.sqrt(simulations_var))
        y_theory.append(theory_val)
        y_theory_Ninf.append(theory_val_Ninf)

        counter += 1

x_pos = np.array(x_pos)
y_simulations = np.array(y_simulations)
y_errs = np.array(y_errs)
y_theory = np.array(y_theory)
y_theory_Ninf = np.array(y_theory_Ninf)


# =========================================================
# PLOT: SIMULATIONS VS THEORY
# =========================================================

plt.figure(figsize=(14, 5))

# simulations: points with error bars
plt.errorbar(
    x_pos,
    y_simulations,
    yerr=y_errs,
    fmt="o",
    capsize=3,
    linestyle="None",
    label="Simulations mean ± std",
    zorder=2
)

# theory: function values as a red curve
plt.plot(
    x_pos,
    y_theory*2.0,
    color="red",
    linewidth=2,
    label=r"Theory $E(k,k')$",
    zorder=5
)

plt.plot(
    x_pos,
    y_theory_Ninf*2.0,
    color="black",
    linewidth=2,
    label=r"Theory $E(k,k')$ for $N\to\infty$",
    zorder=5
)

plt.xticks(
    x_pos,
    x_labels,
    rotation=90
)

plt.xlabel(r"$(k,k')$")
plt.ylabel(r"$E_{k,k'}$")

plt.title(r"Simulations vs theoretical function $E(k,k')$")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# =========================================================
# PLOT: DIFFERENCE SIMULATIONS - THEORY
# =========================================================

diff_vals = y_simulations - y_theory*2.0

plt.figure(figsize=(14, 5))

plt.scatter(
    x_pos,
    diff_vals
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xticks(
    x_pos,
    x_labels,
    rotation=90
)

plt.xlabel(r"$(k,k')$")
plt.ylabel(r"Simulations $-$ Theory")

plt.title(r"Difference in $E_{k,k'}$: simulations minus theory")

plt.grid(True)
plt.tight_layout()
plt.show()

# =========================================================
# PRINT DEGREE PAIRS WHERE SIMULATION - THEORY > 3
# =========================================================

threshold = 0.8

print("=" * 60)
print(f"Degree pairs where simulations - theory > {threshold}:")
print("=" * 60)

for label, sim_val, theory_val, diff_val in zip(
    x_labels,
    y_simulations,
    y_theory,
    diff_vals
):

    if abs(diff_val) > threshold:
        print(
            f"{label}: "
            f"simulation={sim_val:.6f}, "
            f"theory={theory_val:.6f}, "
            f"diff={diff_val:.6f}"
        )