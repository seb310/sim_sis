from pathlib import Path
import numpy as np


def compute_Ekk_upper_triang_for_one_graph(v1, v2, N_vertices, k_values=None):
    """
    Count undirected edges between degree-k and degree-k' nodes.

    Stores each edge once in the upper triangle:
        Ekk[min(k,k'), max(k,k')]
    """

    v1 = np.asarray(v1, dtype=np.int64)
    v2 = np.asarray(v2, dtype=np.int64)

    deg = np.zeros(N_vertices, dtype=np.int64)

    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    if k_values is None:
        k_values = np.arange(deg.max() + 1, dtype=np.int64)
    else:
        k_values = np.asarray(k_values, dtype=np.int64)

    k_to_idx = {int(k): i for i, k in enumerate(k_values)}

    Ekk = np.zeros((len(k_values), len(k_values)), dtype=np.float64)

    d1 = deg[v1]
    d2 = deg[v2]

    for a, b in zip(d1, d2):
        a = int(a)
        b = int(b)

        if a not in k_to_idx or b not in k_to_idx:
            continue

        # force upper triangular storage
        k_low = min(a, b)
        k_high = max(a, b)

        ia = k_to_idx[k_low]
        ib = k_to_idx[k_high]

        Ekk[ia, ib] += 1.0

    return Ekk, k_values, deg

def get_Ekk_one_graph_matching_Skm(graphs_dir, graph_index=0, filename_tag="", k_max_global=20):
    graphs_dir = Path(graphs_dir)

    files = sorted(graphs_dir.glob("graph*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No graph files found")

    f = files[graph_index]
    d = np.load(f)

    N_vertices = int(d["N_vertices_in_LCC"])
    v1 = d["v1_sorted"]
    v2 = d["v2_sorted_by_v1"]

    # IMPORTANT:
    # this makes Ekk[k, kprime] use the actual degree values as indices
    k_values = np.arange(k_max_global + 1, dtype=np.int64)

    Ekk, k_values, deg = compute_Ekk_upper_triang_for_one_graph(
        v1=v1,
        v2=v2,
        N_vertices=N_vertices,
        k_values=k_values
    )

    return Ekk, k_values, deg, f, N_vertices



##############################################
import matplotlib.pyplot as plt


def plot_s_i_with_std(one, t_max=None):
    """
    Plot s(t) and i(t) with mean ± std deviation.
    If t_max is given, only plot t <= t_max.
    """

    t = np.asarray(one["time_grid"])

    s = np.asarray(one["s"])
    i = np.asarray(one["i"])

    std_s = np.sqrt(np.maximum(one["var_s"], 0.0))
    std_i = np.sqrt(np.maximum(one["var_i"], 0.0))

    if t_max is not None:
        mask = t <= t_max
        t = t[mask]
        s = s[mask]
        i = i[mask]
        std_s = std_s[mask]
        std_i = std_i[mask]

    plt.figure(figsize=(8, 5))

    plt.plot(t, s, label="s(t)")
    plt.fill_between(t, s - std_s, s + std_s, alpha=0.3)

    plt.plot(t, i, label="i(t)")
    plt.fill_between(t, i - std_i, i + std_i, alpha=0.3)

    plt.xlabel("t")
    plt.ylabel("fraction")

    if t_max is None:
        plt.title("Mean ± std: s(t), i(t)")
    else:
        plt.title(f"Mean ± std: s(t), i(t), t ≤ {t_max}")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_km_trajectory_with_std(one, k, m, kind="skm"):
    """
    Plot one selected (k,m) entry versus time with mean ± std.

    kind = "skm" or "ikm"
    """

    t = one["time_grid"]

    if kind == "skm":
        mean_arr = one["skm"]
        var_arr = one["var_skm"]
        ylab = f"S_{{{k},{m}}}(t)"
    elif kind == "ikm":
        mean_arr = one["ikm"]
        var_arr = one["var_ikm"]
        ylab = f"I_{{{k},{m}}}(t)"
    else:
        raise ValueError("kind must be 'skm' or 'ikm'")

    if k < 0 or k >= mean_arr.shape[1]:
        raise ValueError(f"k={k} out of bounds for shape {mean_arr.shape}")
    if m < 0 or m >= mean_arr.shape[2]:
        raise ValueError(f"m={m} out of bounds for shape {mean_arr.shape}")

    y = mean_arr[:, k, m]
    std = np.sqrt(np.maximum(var_arr[:, k, m], 0.0))

    plt.figure(figsize=(8, 5))
    plt.plot(t, y, label=f"{kind}[k={k}, m={m}]")
    plt.fill_between(t, y - std, y + std, alpha=0.3)

    plt.xlabel("t")
    plt.ylabel(ylab)
    plt.title(f"Mean ± std: {kind} for k={k}, m={m}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    #############################

def plot_Ekk_scatter(Ekk, k_values=None, include_zeros=False, rotate_xticks=True):
    """
    Plot E_{k,k'} versus the pair (k,k').

    x-axis: degree pair (k,k')
    y-axis: E_{k,k'}
    """

    Ekk = np.asarray(Ekk)

    if Ekk.ndim != 2 or Ekk.shape[0] != Ekk.shape[1]:
        raise ValueError(f"Ekk must be square, got shape {Ekk.shape}")

    if k_values is None:
        k_values = np.arange(Ekk.shape[0], dtype=np.int64)
    else:
        k_values = np.asarray(k_values)

    if len(k_values) != Ekk.shape[0]:
        raise ValueError(
            f"len(k_values)={len(k_values)} does not match Ekk shape {Ekk.shape}"
        )

    x_labels = []
    y_values = []

    for i, k in enumerate(k_values):
        for j, kp in enumerate(k_values):

            value = Ekk[i, j]

            if (not include_zeros) and value == 0:
                continue

            x_labels.append(f"({k},{kp})")
            y_values.append(value)

    if len(y_values) == 0:
        raise RuntimeError("No Ekk entries to plot. Try include_zeros=True.")

    x = np.arange(len(y_values))

    plt.figure(figsize=(10, 5))
    plt.scatter(x, y_values)
    plt.plot(x, y_values, alpha=0.4)

    plt.xticks(x, x_labels, rotation=90 if rotate_xticks else 0)
    plt.xlabel(r"$(k,k')$")
    plt.ylabel(r"$E_{k,k'}$")
    plt.title(r"$E_{k,k'}$ versus degree pair $(k,k')$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

###############################

# -------------------------------
# Plot variance of s(t), i(t)
# -------------------------------
def plot_s_i_variance(one, t_max=None):
    """
    Plot Var[s(t)] and Var[i(t)] on the same plot.
    If t_max is given, only plot t <= t_max.
    """

    t = np.asarray(one["time_grid"])

    var_s = np.asarray(one["var_s"])
    var_i = np.asarray(one["var_i"])

    if t_max is not None:
        mask = t <= t_max
        t = t[mask]
        var_s = var_s[mask]
        var_i = var_i[mask]

    plt.figure(figsize=(8, 5))

    plt.plot(t, var_s, label=r"$\mathrm{Var}[s(t)]$")
    plt.plot(t, var_i, label=r"$\mathrm{Var}[i(t)]$")

    plt.xlabel("t")
    plt.ylabel("variance")

    if t_max is None:
        plt.title("Variance of s(t) and i(t)")
    else:
        plt.title(f"Variance of s(t) and i(t), t ≤ {t_max}")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


###########################################


def read_one_instance_avec_ikm(
    curves_dir,
    instance_number,
    N_processes,
    filename_tag="",
):
    """
    Read one saved curve file for one graph instance and one N_processes value.

    Returns
    -------
    result : dict
        Contains:
            time_grid
            s(t), i(t)
            var_s(t), var_i(t)
            skm(t), ikm(t)
            var_skm(t), var_ikm(t)
            metadata
    """

    curves_dir = Path(curves_dir)

    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))

    if filename_tag != "":
        files = [f for f in files if filename_tag in f.name]

    if not files:
        raise RuntimeError("No curve files found")

    matches = []

    for f in files:
        d = np.load(f)

        inst = int(d["instance_number"])
        nproc = int(d["N_processes"])

        if inst == instance_number and nproc == N_processes:
            matches.append(f)

    if len(matches) == 0:
        raise RuntimeError(
            f"No file found for instance_number={instance_number}, "
            f"N_processes={N_processes}, filename_tag='{filename_tag}'"
        )

    if len(matches) > 1:
        print("Warning: multiple matching files found. Using the first one:")
        for f in matches:
            print("   ", f)

    f = matches[0]
    d = np.load(f)

    # -------------------------------
    # robust key reader
    # handles both var_skm and var_Skm style names
    # -------------------------------
    def get_key(*possible_keys):
        for key in possible_keys:
            if key in d.files:
                return d[key]
        raise KeyError(f"None of these keys found: {possible_keys}")

    time_grid = d["time_grid"]

    mean_fractions = d["mean_fractions"]
    var_fractions = d["var_fractions"]

    mean_skm = d["mean_skm"]
    mean_ikm = d["mean_ikm"]

    var_skm = get_key("var_skm", "var_Skm")
    var_ikm = get_key("var_ikm", "var_Ikm")

    # -------------------------------
    # extract s(t), i(t)
    # assumes SI model:
    # state 0 = S
    # state 1 = I
    # -------------------------------
    s = mean_fractions[:, 0]
    i = mean_fractions[:, 1]

    var_s = var_fractions[:, 0]
    var_i = var_fractions[:, 1]

    print("=" * 60)
    print("Read one instance curve file:")
    print(f)
    print("=" * 60)
    print(f"instance_number = {int(d['instance_number'])}")
    print(f"N_processes     = {int(d['N_processes'])}")
    print(f"N_vertices_full = {int(d['N_vertices_full'])}")
    print(f"N_vertices_LCC  = {int(d['N_vertices_in_LCC'])}")
    print(f"time_grid shape = {time_grid.shape}")
    print(f"s shape         = {s.shape}")
    print(f"i shape         = {i.shape}")
    print(f"skm shape       = {mean_skm.shape}")
    print(f"ikm shape       = {mean_ikm.shape}")
    print("=" * 60)

    return {
        "file": f,

        "time_grid": time_grid,

        # fractions
        "s": s,
        "i": i,
        "var_s": var_s,
        "var_i": var_i,

        "mean_fractions": mean_fractions,
        "var_fractions": var_fractions,

        # skm / ikm
        "skm": mean_skm,
        "ikm": mean_ikm,
        "var_skm": var_skm,
        "var_ikm": var_ikm,

        # metadata
        "instance_number": int(d["instance_number"]),
        "N_processes": int(d["N_processes"]),
        "N_vertices_full": int(d["N_vertices_full"]),
        "N_vertices_in_LCC": int(d["N_vertices_in_LCC"]),
        "p_edges": float(d["p_edges"]),
    }

#################################################

def compute_resolved_by_k_from_km(one, kind="s"):
    """
    Compute s_k(t) or i_k(t) by summing over m.

    kind = "s" gives s_k(t) = sum_m s_{k,m}(t)
    kind = "i" gives i_k(t) = sum_m i_{k,m}(t)
    """

    if kind == "s":
        arr = np.asarray(one["skm"])
    elif kind == "i":
        arr = np.asarray(one["ikm"])
    else:
        raise ValueError("kind must be 's' or 'i'")

    if arr.ndim != 3:
        raise ValueError(f"Expected shape (time, k, m), got {arr.shape}")

    return np.sum(arr, axis=2)

##################################################

def compute_m_resolved_by_k_from_km(one, kind="s"): # sum_{m}(m*f(k,m)), i.e. ms_by_k_1[t, k] = sum_m m * s_{k,m}(t)
    """
    Compute sum_m m * s_{k,m}(t) or sum_m m * i_{k,m}(t).

    kind = "s" gives:
        weighted_sk(t,k) = sum_m m * s_{k,m}(t)

    kind = "i" gives:
        weighted_ik(t,k) = sum_m m * i_{k,m}(t)

    Returns:
        weighted_k with shape (time, k)
    """

    if kind == "s":
        arr = np.asarray(one["skm"])
    elif kind == "i":
        arr = np.asarray(one["ikm"])
    else:
        raise ValueError("kind must be 's' or 'i'")

    if arr.ndim != 3:
        raise ValueError(f"Expected shape (time, k, m), got {arr.shape}")

    # m values: 0, 1, 2, ..., m_max
    m_values = np.arange(arr.shape[2], dtype=float)

    # broadcasting:
    # arr has shape          (time, k, m)
    # m_values has shape             (m,)
    # result still shape     (time, k, m)
    # sum over m gives       (time, k)
    m_by_k = np.sum(arr * m_values, axis=2)

    return m_by_k

##################################################################

def compute_resolved_by_k_uptokm1_from_km(one, kind="s"):
    """
    Compute sum_{m=0}^{k-1} s_{k,m}(t) or i_{k,m}(t).

    kind = "s" gives:
        s_by_k_uptokm1[t,k] = sum_{m=0}^{k-1} s_{k,m}(t)

    kind = "i" gives:
        i_by_k_uptokm1[t,k] = sum_{m=0}^{k-1} i_{k,m}(t)

    Returns shape: (time, k)
    """

    if kind == "s":
        arr = np.asarray(one["skm"])
    elif kind == "i":
        arr = np.asarray(one["ikm"])
    else:
        raise ValueError("kind must be 's' or 'i'")

    if arr.ndim != 3:
        raise ValueError(f"Expected shape (time, k, m), got {arr.shape}")

    K = arr.shape[1]
    M = arr.shape[2]

    k_vals = np.arange(K)[:, None]   # shape (k, 1)
    m_vals = np.arange(M)[None, :]   # shape (1, m)

    # True for m = 0, ..., k-1
    mask = m_vals < k_vals

    return np.sum(arr * mask[None, :, :], axis=2)

