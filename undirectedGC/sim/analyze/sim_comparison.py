import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# ============================================================
# settings
# ============================================================


#============================================================
#
# N_GC = 10^2, p_seed = 0.01, 0.02, 0.04 BUT ON DIFFERENT GRAPHS
#
#============================================================

# sims = [
#     {
#         "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602173214/N100_k5",
#         "filename_tag": "SIsimUNDIRECTED20260602173214",
#         "instance_number": 0,
#         "N_processes": 1000,
#         "t_max": 4,
#     },
#     {
#         "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602173615/N100_k5",
#         "filename_tag": "SIsimUNDIRECTED20260602173615",
#         "instance_number": 0,
#         "N_processes": 1000,
#         "t_max": 4,
#     },
#     {
#         "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602174359/N100_k5",
#         "filename_tag": "SIsimUNDIRECTED20260602174359",
#         "instance_number": 0,
#         "N_processes": 1000,
#         "t_max": 4,
#     },
# ]



#============================================================
#
# N_GC = 10^2, 10^3, 10^4
#
#============================================================

sims = [    {

        "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260603074602/N100_k5",
        "filename_tag": "SIsimUNDIRECTED20260603074602",
        "instance_number": 0,
        "N_processes": 10000,
        "t_max": 4,
    }
    ,{

        "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602175815/N1000_k5",
        "filename_tag": "SIsimUNDIRECTED20260602175815",
        "instance_number": 0,
        "N_processes": 10000,
        "t_max": 4,
    },
    {

        "base_dir": "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260603063452/N10000_k5",
        "filename_tag": "SIsimUNDIRECTED20260603063452",
        "instance_number": 0,
        "N_processes": 10000,
        "t_max": 4,
    }           ]

#============================================================
#
# N_GC = 10^2, 10 different realizations, all parameters the same between realizations
#
#============================================================

# base_dir = "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260603074602/N100_k5"
# filename_tag = "SIsimUNDIRECTED20260603074602"
# N_processes = 10000
# t_max = 4

# sims = [
#     {
#         "base_dir": base_dir,
#         "filename_tag": filename_tag,
#         "instance_number": instance_number,
#         "N_processes": N_processes,
#         "t_max": t_max,
#     }
#     for instance_number in range(10)
# ]

# #============================================================
# #
# # N_GC = 10^3, 10 different realizations, all parameters the same between realizations
# #
# #============================================================

# base_dir= "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260602175815/N1000_k5"
# filename_tag= "SIsimUNDIRECTED20260602175815"
# N_processes = 10000
# t_max = 4

# sims = [
#     {
#         "base_dir": base_dir,
#         "filename_tag": filename_tag,
#         "instance_number": instance_number,
#         "N_processes": N_processes,
#         "t_max": t_max,
#     }
#     for instance_number in range(10)
# ]

#============================================================
#
# N_GC = 10^4, 10 different realizations, all parameters the same between realizations
#
#============================================================

# base_dir= "/home/lnf/Desktop/00_sim_SI/SIsimUNDIRECTED20260603063452/N10000_k5"
# filename_tag= "SIsimUNDIRECTED20260603063452"
# N_processes = 10000
# t_max = 4

# sims = [
#     {
#         "base_dir": base_dir,
#         "filename_tag": filename_tag,
#         "instance_number": instance_number,
#         "N_processes": N_processes,
#         "t_max": t_max,
#     }
#     for instance_number in range(10)
# ]


# ============================================================
# loader
# ============================================================

def load_sim_curve(sim):
    curves_dir = Path(sim["base_dir"]) / "Curves"

    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))
    files = [f for f in files if sim["filename_tag"] in f.name]

    matches = []

    for f in files:
        d = np.load(f, allow_pickle=True)

        inst = int(d["instance_number"])
        nproc = int(d["N_processes"])

        if inst == sim["instance_number"] and nproc == sim["N_processes"]:
            matches.append(f)

    if len(matches) == 0:
        raise RuntimeError(
            f"No curve file found: "
            f"instance_number={sim['instance_number']}, "
            f"N_processes={sim['N_processes']}"
        )

    if len(matches) > 1:
        print("Warning: multiple matches. Using first:")
        for f in matches:
            print("   ", f)

    d = np.load(matches[0], allow_pickle=True)

    # metadata loaded from saved curve file
    N_v = int(d["N_vertices_full"])
    N_connected = int(d["N_vertices_in_LCC"])
    N_r = int(d["N_processes"])

    seed_style = str(d["seed_style"])
    fractions_initial = d["fractions_initial"]

    # for SI, fractions_initial = [p_I]
    p_seed = float(fractions_initial[0])

    name = (
        fr"$N_v={N_v}$, "
        fr"$N_{{LCC}}={N_connected}$, "
        fr"seed_style={seed_style}, "
        fr"$p_{{seed}}={p_seed:g}$, "
        fr"$N_r={N_r}$"
    )

    time_grid = d["time_grid"]
    mean_fractions = d["mean_fractions"]
    var_fractions = d["var_fractions"]

    s = mean_fractions[:, 0]
    i = mean_fractions[:, 1]

    var_s = var_fractions[:, 0]
    var_i = var_fractions[:, 1]

    plot_mask = time_grid <= sim["t_max"]

    return {
        "name": name,
        "path": matches[0],
        "time": time_grid,
        "mask": plot_mask,
        "s": s,
        "i": i,
        "var_s": var_s,
        "var_i": var_i,
        "N_v": N_v,
        "N_connected": N_connected,
        "N_r": N_r,
        "seed_style": seed_style,
        "fractions_initial": fractions_initial,
        "p_seed": p_seed,
    }


loaded = []

for sim in sims:
    try:
        loaded.append(load_sim_curve(sim))
    except RuntimeError:
        print(f"Skipping instance_number={sim['instance_number']}: no matching curve file")

# ============================================================
# plot means: s and i for all simulations
# ============================================================

plt.figure(figsize=(10, 6))

linestyles = ["-", "--", "-.", ":"]
markers = ["", "", "", ""]

for idx, sim in enumerate(loaded):
    t = sim["time"]
    mask = sim["mask"]

    ls = linestyles[idx % len(linestyles)]

    plt.plot(
        t[mask],
        sim["s"][mask],
        linewidth=2.5,
        linestyle=ls,
        label=fr"{sim['name']}: $s(t)$"
    )

    plt.plot(
        t[mask],
        sim["i"][mask],
        linewidth=1.8,
        linestyle=ls,
        alpha=0.65,
        label=fr"{sim['name']}: $i(t)$"
    )

plt.xlabel(r"$t$")
plt.ylabel(r"mean fraction")
plt.title(r"Mean $s(t)$ and $i(t)$ for all simulations")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# plot variances: var(s) and var(i) for all simulations
# ============================================================

plt.figure(figsize=(10, 6))

for sim in loaded:
    t = sim["time"]
    mask = sim["mask"]

    plt.plot(
        t[mask],
        sim["var_s"][mask]*sim['N_connected'],
        linewidth=2,
        label=fr"{sim['name']}: $\mathrm{{Var}}(s)$"
    )

    plt.plot(
        t[mask],
        sim["var_i"][mask]*sim['N_connected'],
        linewidth=2,
        linestyle="--",
        label=fr"{sim['name']}: $\mathrm{{Var}}(i)$"
    )

plt.xlabel(r"$t$")
plt.ylabel(r"variance $\times N_{\mathrm{GC}}$")
plt.title(r"Variance of $s(t)$ and $i(t)$ for all simulations, multiplied by $N_{\mathrm{GC}}$ to check scaling")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# max variances and all pairwise ratios SIM i / SIM j
# ============================================================

from itertools import combinations

def latex_sci_int(n):
    n = int(n)

    if n <= 0:
        return str(n)

    exponent = int(np.log10(n))

    if n == 10**exponent:
        return rf"10^{{{exponent}}}"
    else:
        coeff = n / 10**exponent
        return rf"{coeff:g}\times 10^{{{exponent}}}"


# ============================================================
# first compute max variances for every simulation
# ============================================================

print("\nMAX VARIANCES")
print("=============")

for idx, sim in enumerate(loaded, start=1):
    mask = sim["mask"]

    var_s_masked = sim["var_s"][mask]
    var_i_masked = sim["var_i"][mask]
    time_masked = sim["time"][mask]

    max_var_s = np.max(var_s_masked)
    max_var_i = np.max(var_i_masked)

    t_max_var_s = time_masked[np.argmax(var_s_masked)]
    t_max_var_i = time_masked[np.argmax(var_i_masked)]

    sim["max_var_s"] = max_var_s
    sim["max_var_i"] = max_var_i
    sim["t_max_var_s"] = t_max_var_s
    sim["t_max_var_i"] = t_max_var_i

    print(f"\nSIM {idx}")
    print(f"N_v        = {sim['N_v']}")
    print(f"N_GC       = {sim['N_connected']}")
    print(f"max Var(s) = {max_var_s:.8e} at t = {t_max_var_s:.5f}")
    print(f"max Var(i) = {max_var_i:.8e} at t = {t_max_var_i:.5f}")


# ============================================================
# then print all pairwise ratios
# ============================================================

print("\nLaTeX table:\n\n")
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\begin{tabular}{lccc}")
print(r"\hline")
print(
    r"Comparison & "
    r"$\max_t\mathrm{Var}(s)_i/\max_t\mathrm{Var}(s)_j$ & "
    r"$\max_t\mathrm{Var}(i)_i/\max_t\mathrm{Var}(i)_j$ & "
    r"$\sqrt{N_{\mathrm{GC},j}/N_{\mathrm{GC},i}}$ \\"
)
print(r"\hline")

for i, j in combinations(range(len(loaded)), 2):
    sim_i = loaded[i]
    sim_j = loaded[j]

    ratio_max_var_s = sim_i["max_var_s"] / sim_j["max_var_s"]
    ratio_max_var_i = sim_i["max_var_i"] / sim_j["max_var_i"]

    N_GC_i = sim_i["N_connected"]
    N_GC_j = sim_j["N_connected"]

    sqrt_N_GC_j_over_N_GC_i = np.sqrt(N_GC_j / N_GC_i)

    print(
        rf"SIM {i+1} / SIM {j+1} & "
        rf"{ratio_max_var_s:.8f} & "
        rf"{ratio_max_var_i:.8f} & "
        rf"{sqrt_N_GC_j_over_N_GC_i:.8f} \\"
    )

print(r"\hline")
print(r"\end{tabular}")

caption_parts = []

for i, sim in enumerate(loaded):
    N_GC_i_latex = latex_sci_int(sim["N_connected"])

    caption_parts.append(
        rf"$N_{{\mathrm{{GC}},{i+1}}}={N_GC_i_latex}$"
    )

caption_text = ", ".join(caption_parts)

print(
    rf"\caption{{Pairwise ratios of maximum variances between simulations $i$ and $j$, "
    rf"compared with the corresponding scaling factor "
    rf"$\sqrt{{N_{{\mathrm{{GC}},j}}/N_{{\mathrm{{GC}},i}}}}$. "
    rf"{caption_text}.}}"
)

print(r"\end{table}")






print("\n\n\nBE WARY THAT THERE IS REINITIALIZATION FOR I(t=0)=0 CASES!")