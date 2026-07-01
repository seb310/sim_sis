import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from avg_over_instances_calculator import aggregate_over_instances

# =========================================================
# PARAMETERS
# =========================================================
sim_ID = "SIsimUNDIRECTED20260521114005"
Nv = "1000"
k = "5"
times_to_plot = [0.0,1.0,2.0]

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
t2 = 30.0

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

# =========================================================
# 2. FRACTIONS: INTRA vs INTER VARIANCE
# =========================================================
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

# =========================================================
# 3. SKM CURVES (NON-EMPTY ONLY)
# =========================================================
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


# =========================================================
# 4. SKM CONSISTENCY CHECK
# =========================================================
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

# ---------------------------------------------------------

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

# =========================================================
# 5. VAR(S) - VAR(I)
# =========================================================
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



# =========================================================
# 6. SKM TIME SLICES
# =========================================================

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

# ---------------------------------------------------------
# ONLY NONZERO TICKS
# ---------------------------------------------------------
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



# Inter instance variance

plt.figure(figsize=(8, 5))


plt.plot(
    t,
    var_f_inter[:, state_to_plot],
    label="Inter-instance variance"
)




plt.xlabel("Time")
plt.ylabel("Variance")

plt.title(
    f"Variance decomposition of state {state_to_plot}"
)

plt.legend()
plt.tight_layout()
plt.show()


# =========================================================
# 7. INTER-INSTANCE VARIANCE vs BINOMIAL EXPECTATION
# =========================================================

plt.figure(figsize=(8, 5))

# inter-instance variance of S
plt.plot(
    t,
    var_f_inter[:, state_to_plot],
    label="Inter-instance variance"
)

# ---------------------------------------------------------
# Binomial reference:
# Var(S/N) = s(1-s)/N
# ---------------------------------------------------------
N_int = int(Nv)

s_mean = mean_f[:, state_to_plot]

binomial_var = s_mean * (1.0 - s_mean) / N_int

plt.plot(
    t,
    binomial_var,
    linestyle="--",
    linewidth=2,
    label=r"$s(1-s)/N$"
)

plt.xlabel("Time")
plt.ylabel("Variance")

plt.title(
    f"Inter-instance variance vs binomial expectation"
)

plt.legend()
plt.tight_layout()
plt.show()