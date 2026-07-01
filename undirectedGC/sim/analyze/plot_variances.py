from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

base_dir = Path(
    "/Users/smorel/Repos/SHAREDsimSIundirected/simulation_outputs/00_sim_SI"
)

# Change this to the actual generated folder name.
sim_ID = "SIsimUNDIRECTED20260603143153"

run_dir = base_dir / sim_ID


def load_latest_curve(curves_dir):
    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))
    if not files:
        raise RuntimeError(f"No curve files found in {curves_dir}")

    # Use the file with the largest N_processes.
    best_file = None
    best_nproc = -1

    for f in files:
        d = np.load(f)
        nproc = int(d["N_processes"])
        if nproc > best_nproc:
            best_nproc = nproc
            best_file = f

    d = np.load(best_file)
    print(f"Loaded {best_file}")
    print(f"N_processes = {int(d['N_processes'])}")
    print(f"N_vertices_in_LCC = {int(d['N_vertices_in_LCC'])}")

    t = d["time_grid"]
    mean_s = d["mean_fractions"][:, 0]  # state 0 = susceptible fraction
    var_s = d["var_fractions"][:, 0]  # state 0 = susceptible fraction

    return t, mean_s, var_s


# t1000, var_s_1000 = load_latest_curve(run_dir / "N1000_k5" / "Curves")
# t10000, var_s_10000 = load_latest_curve(run_dir / "N10000_k5" / "Curves")
# Loop over all N_k directories and load the curves
N_k_dirs = sorted(run_dir.glob("N*_k5"))
t_var_s_data = {}
for N_k_dir in N_k_dirs:
    N_k_str = N_k_dir.name  # e.g., "N1000_k5"
    N_str = N_k_str.split("_")[0]  # e.g., "N1000"
    N = int(N_str[1:])  # Extract the number from "N1000" -> 1000
    t, mean_s, var_s = load_latest_curve(N_k_dir / "Curves")
    t_var_s_data[N] = (t, mean_s, var_s)

print("Loaded curves for N =", list(t_var_s_data.keys()))

fig = plt.figure(figsize=(12, 12))
gs = fig.add_gridspec(3, 2)
ax = [
    fig.add_subplot(gs[0, 0]),
    fig.add_subplot(gs[0, 1]),
    fig.add_subplot(gs[1, :]),
    fig.add_subplot(gs[2, :]),
]

### --- Plot 0 - Variance of susceptible fraction for all N--- ###
for N, (t, mean_s, var_s) in t_var_s_data.items():
    ax[0].plot(t, var_s, linewidth=1, label=f"N={N}")
ax[0].set_xlabel("t")
ax[0].set_ylabel("Var[s(t)]")
ax[0].set_title("Variance of susceptible fraction")
ax[0].legend()
ax[0].grid(True, alpha=0.3)
ax[0].set_xlim(0, 10)

### --- Plot 1 - Rescaled variance to check for 1/N scaling --- ###
for N, (t, mean_s, var_s) in t_var_s_data.items():
    ax[1].plot(t, N * var_s, linewidth=1, label=f"N={N}")
ax[1].set_xlabel("t")
ax[1].set_ylabel("N * Var[s(t)]")
ax[1].set_title("Rescaled variance N * Var[s(t)]")
ax[1].legend()
ax[1].grid(True, alpha=0.3)
ax[1].set_xlim(0, 10)

### --- Plot 2 - Log-Log scaling at fixed time --- ###
target_times = [0.5, 1.0, 1.5]

for target_time in target_times:
    N_values = []
    var_s_values = []
    for N, (t, mean_s, var_s) in t_var_s_data.items():
        idx = np.argmin(np.abs(t - target_time))
        N_values.append(N)
        var_s_values.append(var_s[idx])
    color = (
        ax[2]
        .scatter(N_values, var_s_values, label=f"t={target_time}", s=50, marker="x")
        .get_facecolor()[0]
    )
    log_N = np.log(N_values)
    log_var_s = np.log(var_s_values)
    slope, intercept = np.polyfit(log_N, log_var_s, 1)
    print(f"Scaling exponent: {slope:.2f}")
    N_fit = np.array([min(N_values), max(N_values)])
    var_fit = np.exp(intercept) * N_fit**slope
    ax[2].plot(
        N_fit,
        var_fit,
        linestyle="--",
        color=color,
        label=f"Scaling exponent: {slope:.2f}",
    )
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xlabel("N")
ax[2].set_ylabel(r"$\mathrm{Var}[s_N(t)]$")
ax[2].legend()
ax[2].set_title("Scaling behaviour at fixed times")
ax[2].grid(True, alpha=0.3)

### --- Plot 3 - Log-Log scaling at fixed epidemic state --- ###
target_s_values = [0.9, 0.5, 0.1]

for target_s in target_s_values:
    vars_at_state = []

    for N, (t, mean_s, var_s) in t_var_s_data.items():
        idx = np.argmin(np.abs(mean_s - target_s))
        vars_at_state.append(var_s[idx])

    vars_at_state = np.array(vars_at_state)

    slope, intercept = np.polyfit(
        np.log(list(t_var_s_data.keys())), np.log(vars_at_state), 1
    )

    ax[3].scatter(
        list(t_var_s_data.keys()),
        vars_at_state,
        label=f"s={target_s}",
        s=50,
        marker="x",
    )
    ax[3].plot(
        list(t_var_s_data.keys()),
        np.exp(intercept) * np.array(list(t_var_s_data.keys())) ** slope,
        linestyle="--",
        label=f"Scaling exponent: {slope:.2f}",
    )
ax[3].set_xscale("log")
ax[3].set_yscale("log")
ax[3].set_xlabel("N")
ax[3].set_ylabel(r"$\mathrm{Var}[s_N]$ at fixed $s$")
ax[3].legend()
ax[3].set_title("Scaling behaviour at fixed epidemic states")
ax[3].grid(True, alpha=0.3)

for axis, label in zip(ax, ["(a)", "(b)", "(c)", "(d)"]):
    axis.text(
        0.00,
        1.1,
        label,
        transform=axis.transAxes,
        fontsize=12,
        va="top",
        ha="left",
    )

plt.tight_layout()
plt.savefig("variance_scaling_analysis.pdf", dpi=300)
# plt.show()

# ax[0].plot(t_var_s_data[1000][0], t_var_s_data[1000][1], linewidth=1, label="N=1000")
# ax[0].plot(
#     t_var_s_data[10000][0],
#     t_var_s_data[10000][1],
#     linewidth=1,
#     ls="--",
#     label="N=10000",
# )
# ax[0].set_xlabel("t")
# ax[0].set_ylabel("Var[s(t)]")
# ax[0].set_title("Variance of susceptible fraction")
# ax[0].legend()
# ax[0].grid(True, alpha=0.3)
# ax[0].set_xlim(0, 10)

# ### --- Plot 2 - Scaling behavior of max Var[s(t)] with N --- ###
# max_var_s_1000 = np.max(var_s_1000)
# max_var_s_10000 = np.max(var_s_10000)

# theoretical_scaling = lambda N: 1 / N  # Example theoretical scaling

# ax[1].scatter(1000, max_var_s_1000, label="N=1000", color="blue")
# ax[1].scatter(10000, max_var_s_10000, label="N=10000", color="orange")
# ax[1].plot(
#     np.logspace(3, 4, 100),
#     theoretical_scaling(np.logspace(3, 4, 100)),
#     label="Theoretical 1/N scaling",
#     color="green",
#     linestyle="--",
# )
# ax[1].set_xlabel("N")
# ax[1].set_ylabel("max Var[s(t)]")
# ax[1].set_title("Scaling of max Var[s(t)] with N")
# ax[1].legend()
# ax[1].grid(True, alpha=0.3)
# ax[1].set_xscale("log")
# ax[1].set_yscale("log")

# plt.tight_layout()
# plt.show()

# # plt.figure(figsize=(8, 5))

# # plt.plot(t1000, 1 * var_s_1000, linewidth=1, label="N=1000")
# # plt.plot(t10000, 1 * var_s_10000, linewidth=1, ls="--", label="N=10000")

# # plt.xlabel("t")
# # plt.ylabel("Var[s(t)]")
# # plt.title("Variance of susceptible fraction")
# # plt.legend()
# # plt.grid(True, alpha=0.3)
# # plt.tight_layout()
# # plt.show()
