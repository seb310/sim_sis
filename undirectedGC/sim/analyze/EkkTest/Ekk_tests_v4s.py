import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

from calculator import *

# ===========================================================================
# === HELPER FUNCTIONS =======================================================
# ===========================================================================


def load_graph(graphs_dir, filename_tag, instance_index, Kmax):
    """
    Load a graph .npz file and compute derived graph quantities.

    Parameters
    ----------
    graphs_dir : Path
        Directory containing graph*.npz files.
    filename_tag : str
        Only files whose name contains this tag are considered.
    instance_index : int
        Index into the sorted, filtered file list.
    Kmax : int
        Global degree cutoff used in the simulation.

    Returns
    -------
    dict with keys:
        N_GC        - number of vertices in the giant component
        v1, v2      - edge endpoint arrays (int32)
        k_values    - np.arange(Kmax+1, dtype=int32)
        deg         - per-vertex degree array
        n_k         - degree count array (length Kmax+1)
        Pk          - normalised degree distribution P(k)
        populated   - boolean mask of degrees with Pk > 0
        Ekk         - upper-triangular E_{kk'} matrix
        Ekk_diag    - diagonal of Ekk (1-D)
        Ekk_offdiag - symmetrised off-diagonal of Ekk
        total_edges - total number of edges (= Ekk.sum())
        total_wedges- total number of centred wedges
    """
    files = sorted(graphs_dir.glob("graph*.npz"))
    files = [f for f in files if filename_tag in f.name]

    f = files[instance_index]
    d = np.load(f)

    N_GC = int(d["N_vertices_in_LCC"])
    v1 = np.asarray(d["v1_sorted"], dtype=np.int32)
    v2 = np.asarray(d["v2_sorted_by_v1"], dtype=np.int32)

    # k_values uses actual degree integers as array indices
    k_values = np.arange(Kmax + 1, dtype=np.int32)

    deg = np.zeros(N_GC, dtype=np.int32)
    np.add.at(deg, v1, 1)
    np.add.at(deg, v2, 1)

    n_k = np.bincount(deg.astype(int), minlength=Kmax + 1)
    Pk = n_k / N_GC
    populated = Pk > 0

    # Build upper-triangular E_{kk'} matrix
    # IMPORTANT: stored upper-triangular; must symmetrise before off-diag use
    k_to_idx = {int(k): i for i, k in enumerate(k_values)}
    Ekk = np.zeros((len(k_values), len(k_values)), dtype=np.float64)

    for a, b in zip(deg[v1], deg[v2]):
        a, b = int(a), int(b)
        if a not in k_to_idx or b not in k_to_idx:
            continue
        ia = k_to_idx[min(a, b)]
        ib = k_to_idx[max(a, b)]
        Ekk[ia, ib] += 1.0

    Ekk_diag = np.diag(Ekk)
    # Symmetrise to count every off-diagonal edge twice
    Ekk_offdiag = Ekk + Ekk.T - 2 * np.diag(Ekk_diag)

    total_edges = Ekk.sum()
    total_wedges = np.sum(n_k * (k_values * (k_values - 1) / 2.0))

    return dict(
        N_GC=N_GC,
        v1=v1,
        v2=v2,
        k_values=k_values,
        deg=deg,
        n_k=n_k,
        Pk=Pk,
        populated=populated,
        Ekk=Ekk,
        Ekk_diag=Ekk_diag,
        Ekk_offdiag=Ekk_offdiag,
        total_edges=total_edges,
        total_wedges=total_wedges,
    )


def load_curves(curves_dir, filename_tag, instance_number, N_processes):
    """
    Find and load the curves .npz file matching the given instance/N_processes.

    Parameters
    ----------
    curves_dir : Path
    filename_tag : str
    instance_number : int
    N_processes : int

    Returns
    -------
    np.lib.npyio.NpzFile
    """
    files = sorted(curves_dir.glob("curves_instanceNo*.npz"))
    files = [f for f in files if filename_tag in f.name]

    matches = []
    for f in files:
        d = np.load(f)
        if (
            int(d["instance_number"]) == instance_number
            and int(d["N_processes"]) == N_processes
        ):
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

    return np.load(matches[0])


def get_key(d, *possible_keys):
    """
    Load a value from an NpzFile by trying several possible key names in order.
    Handles renamed keys across simulation versions.
    """
    for key in possible_keys:
        if key in d.files:
            return d[key]
    raise KeyError(f"None of these keys found: {possible_keys}")


def compute_phi_fields(mean_skm, mean_ikm, Pk):
    """
    Normalise the raw s_{k,m} and i_{k,m} histograms by P(k) to obtain the
    conditional occupation probabilities phi_{s,k,m} and phi_{i,k,m}.

    phi_{s/i,k,m}(t) = mean_s/i_km(t) / P(k)

    Also returns the m-summed marginals phi_{s/i,k}(t) = sum_m phi_{s/i,k,m}(t).

    Parameters
    ----------
    mean_skm, mean_ikm : ndarray, shape (T, K, M)
    Pk : ndarray, shape (K,)

    Returns
    -------
    phi_s_k_m, phi_i_k_m : ndarray, shape (T, K, M)
    phi_s_k, phi_i_k     : ndarray, shape (T, K)
    """
    phi_s_k_m = np.zeros_like(mean_skm, dtype=float)
    phi_i_k_m = np.zeros_like(mean_ikm, dtype=float)

    np.divide(mean_skm, Pk[None, :, None], out=phi_s_k_m, where=(Pk[None, :, None] > 0))
    np.divide(mean_ikm, Pk[None, :, None], out=phi_i_k_m, where=(Pk[None, :, None] > 0))

    phi_s_k = np.sum(phi_s_k_m, axis=2)
    phi_i_k = np.sum(phi_i_k_m, axis=2)

    return phi_s_k_m, phi_i_k_m, phi_s_k, phi_i_k


def compute_m_moments(phi_s_k_m, phi_i_k_m):
    """
    Compute the first moments of the infected- and susceptible-neighbour counts
    (m and mbar = k - m) weighted by phi_{s/i,k,m}.

    Returns
    -------
    m_phi_s_k    : sum_m  m * phi_{s,k,m}     shape (T, K)
    m_phi_i_k    : sum_m  m * phi_{i,k,m}     shape (T, K)
    mbar_phi_s_k : sum_m (k-m) * phi_{s,k,m} shape (T, K)
    mbar_phi_i_k : sum_m (k-m) * phi_{i,k,m} shape (T, K)
    """
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)

    m_grid = m_vals[None, None, :]  # (1, 1, M)
    mbar_grid = k_vals[None, :, None] - m_grid  # (1, K, M)

    m_phi_s_k = np.sum(m_grid * phi_s_k_m, axis=2)
    m_phi_i_k = np.sum(m_grid * phi_i_k_m, axis=2)
    mbar_phi_s_k = np.sum(mbar_grid * phi_s_k_m, axis=2)
    mbar_phi_i_k = np.sum(mbar_grid * phi_i_k_m, axis=2)

    return m_phi_s_k, m_phi_i_k, mbar_phi_s_k, mbar_phi_i_k


def compute_Ekk_phi_sums(phi_s_k, Ekk_diag, Ekk_offdiag):
    """
    Compute the closure-independent E_{kk'}-weighted sums of phi_s products.

    Returns
    -------
    sum_diag    : sum_k E_{k,k} phi_{s,k}^2             shape (T,)
    sum_offdiag : sum_{k1 != k2} E_{k1,k2} phi_{s,k1} phi_{s,k2}  shape (T,)
    sum_full    : sum_diag + sum_offdiag                 shape (T,)
    """
    sum_diag = np.sum(Ekk_diag[None, :] * phi_s_k**2, axis=1)

    outer = phi_s_k[:, :, None] * phi_s_k[:, None, :]
    sum_offdiag = np.sum(Ekk_offdiag[None, :, :] * outer, axis=(1, 2))

    return sum_diag, sum_offdiag, sum_diag + sum_offdiag


def compute_cavity_closure(
    phi_s_k_m, phi_s_k, mbar_phi_s_k, mbar_phi_i_k, Ekk_diag, Ekk_offdiag
):
    """
    Compute the cavity closure for theta_SS and the resulting variance
    contributions.

    cavity_phi_s_k(t)         = phi_s_k(t) - phi_s_{k,k}(t)
      (excludes the m=k diagonal term; removes the "self" from k-neighbourhood)

    theta_SS_cavity_{k1,k2}   = cavity_phi_s_k1
                                 * mbar_phi_s_k2 / (mbar_phi_s_k2 + mbar_phi_i_k2)

    Returns
    -------
    sum_diag_theta    : sum_k E_{k,k} theta_SS_cav_{k,k}         shape (T,)
    sum_offdiag_theta : sum_{k1!=k2} E_{k1,k2} theta_SS_cav_{k1,k2}  shape (T,)
    """
    _, K, _ = phi_s_k_m.shape

    # cavity_phi_s_k: remove the m=k bin
    phi_s_k_k = np.zeros_like(phi_s_k)
    for k in range(K):
        phi_s_k_k[:, k] = phi_s_k_m[:, k, k]
    cavity_phi_s_k = phi_s_k - phi_s_k_k

    denom = mbar_phi_s_k + mbar_phi_i_k
    frac_mbar_s_k = np.zeros_like(mbar_phi_s_k)
    np.divide(mbar_phi_s_k, denom, out=frac_mbar_s_k, where=(denom > 0))

    theta = cavity_phi_s_k[:, :, None] * frac_mbar_s_k[:, None, :]  # (T, K, K)

    diag_theta = np.diagonal(theta, axis1=1, axis2=2)
    sum_diag = np.sum(Ekk_diag[None, :] * diag_theta, axis=1)
    sum_offdiag = np.sum(Ekk_offdiag[None, :, :] * theta, axis=(1, 2))

    return sum_diag, sum_offdiag


def compute_closure_B(
    mbar_phi_s_k, mbar_phi_i_k, m_phi_s_k, m_phi_i_k, Ekk_diag, Ekk_offdiag
):
    """
    Compute closure B for theta_SS and the resulting variance contributions.

    theta_SS_B_{k1,k2} = mbar_phi_s_k1 * mbar_phi_s_k2
                         / (  mbar_phi_s_k1 * mbar_phi_s_k2
                            + mbar_phi_i_k1 * m_phi_s_k2
                            + m_phi_s_k1    * mbar_phi_i_k2
                            + m_phi_i_k1    * m_phi_i_k2 )

    Returns
    -------
    sum_diag_theta    : sum_k E_{k,k} theta_SS_B_{k,k}           shape (T,)
    sum_offdiag_theta : sum_{k1!=k2} E_{k1,k2} theta_SS_B_{k1,k2} shape (T,)
    """
    num = mbar_phi_s_k[:, :, None] * mbar_phi_s_k[:, None, :]
    denom = (
        mbar_phi_s_k[:, :, None] * mbar_phi_s_k[:, None, :]
        + mbar_phi_i_k[:, :, None] * m_phi_s_k[:, None, :]
        + m_phi_s_k[:, :, None] * mbar_phi_i_k[:, None, :]
        + m_phi_i_k[:, :, None] * m_phi_i_k[:, None, :]
    )

    theta = np.zeros_like(num)
    np.divide(num, denom, out=theta, where=(denom > 0))

    diag_theta = np.diagonal(theta, axis1=1, axis2=2)
    sum_diag = np.sum(Ekk_diag[None, :] * diag_theta, axis=1)
    sum_offdiag = np.sum(Ekk_offdiag[None, :, :] * theta, axis=(1, 2))

    return sum_diag, sum_offdiag


def compute_variance_decomposition(
    N_GC,
    n_k,
    phi_s_k,
    sum_Ekk_diag_phi2,
    sum_Ekk_offdiag_phi2,
    sum_diag_theta,
    sum_offdiag_theta,
):
    """
    Assemble the three additive variance contributions for a given closure.

    Var(s) ≈ var_binom + var_diag_closure + var_offdiag_closure

    where
      var_binom           = sum_k n_k phi_s_k (1-phi_s_k) / N^2
      var_diag_closure    = (sum_k E_{kk} theta_{kk} - sum_k E_{kk} phi_s_k^2) / N^2
      var_offdiag_closure = (sum_{k1!=k2} E_{k1k2} theta_{k1k2}
                             - sum_{k1!=k2} E_{k1k2} phi_s_k1 phi_s_k2) / N^2

    Returns
    -------
    var_binom, var_diag, var_offdiag, var_full  each shape (T,)
    """
    N2 = N_GC**2
    var_binom = np.sum(n_k[None, :] * phi_s_k * (1 - phi_s_k), axis=1) / N2
    var_diag = (sum_diag_theta - sum_Ekk_diag_phi2) / N2
    var_offdiag = (sum_offdiag_theta - sum_Ekk_offdiag_phi2) / N2
    var_full = var_binom + var_diag + var_offdiag
    return var_binom, var_diag, var_offdiag, var_full


def compute_wedge_counts(n_k, phi_s_k_m, phi_i_k_m):
    """
    Count the six types of centred wedges (ordered by centre state, unordered
    endpoint pair) using the m-resolved occupation fields.

    Wedge notation: X-Y-Z means Y is the centre, X and Z are endpoints.
      SSS, SSI, ISI  (S-centred)
      SIS, SII, III  (I-centred)

    Returns
    -------
    SSS, SSI, ISI, SIS, SII, III  each shape (T,)
    """
    _, K, M = phi_s_k_m.shape
    m_vals = np.arange(M)
    k_vals = np.arange(K)
    m_grid = m_vals[None, None, :]
    mbar_grid = k_vals[None, :, None] - m_grid

    binom_mbar_2 = np.where(mbar_grid >= 2, mbar_grid * (mbar_grid - 1) / 2.0, 0.0)
    binom_m_2 = np.where(m_grid >= 2, m_grid * (m_grid - 1) / 2.0, 0.0)
    m_mbar = m_grid * mbar_grid

    # S-centred wedges
    SSS = np.sum(n_k[None, :, None] * phi_s_k_m * binom_mbar_2, axis=(1, 2))
    SSI = np.sum(n_k[None, :, None] * phi_s_k_m * m_mbar, axis=(1, 2))
    ISI = np.sum(n_k[None, :, None] * phi_s_k_m * binom_m_2, axis=(1, 2))

    # I-centred wedges
    SIS = np.sum(n_k[None, :, None] * phi_i_k_m * binom_mbar_2, axis=(1, 2))
    SII = np.sum(n_k[None, :, None] * phi_i_k_m * m_mbar, axis=(1, 2))
    III = np.sum(n_k[None, :, None] * phi_i_k_m * binom_m_2, axis=(1, 2))

    return SSS, SSI, ISI, SIS, SII, III


def count_triangles_edge_list(N_vertices, v1, v2):
    """
    Count the number of triangles in the graph using an edge-list traversal.

    Builds a neighbour-set adjacency representation, then counts ordered
    triples u < v < w such that all three edges exist. Each triangle is
    counted exactly once.
    """
    neigh = [set() for _ in range(N_vertices)]
    for a, b in zip(v1, v2):
        a, b = int(a), int(b)
        if a == b:
            continue
        neigh[a].add(b)
        neigh[b].add(a)

    triangles = 0
    for u in range(N_vertices):
        Nu_greater = [v for v in neigh[u] if v > u]
        for v in Nu_greater:
            triangles += sum(1 for w in Nu_greater if w > v and w in neigh[v])

    return triangles


def compute_dVarS_dt_closure1(beta, N_GC, local_contribution_S_SI, SI, SIS, SSI):
    """
    Compute d Var(s) / dt using the first closure expression.

    Formula (unnormalized):
      dVar(S)/dt = 2 beta [S][SI]_local - beta [SI] - 4 beta [SIS] - 2 beta [SSI]

    Divided by N_GC^2 to give the variance of s = S/N_GC.

    Returns
    -------
    dVarS_dt : ndarray, shape (T,)  (normalised by N^2)
    """
    dVarS_dt = (
        2 * beta * local_contribution_S_SI - beta * SI - 4 * beta * SIS - 2 * beta * SSI
    )
    return dVarS_dt / (N_GC**2)


def compute_SI_and_cov_contributions(beta, N_GC, local_contribution_S_SI, SI, SIS, SSI):
    """
    Compute the contributions to d Var(s) / dt from the [SI] term and the
    covariance terms in the first closure.

    Returns
    -------
    SI_contribution : ndarray, shape (T,)  (normalised by N^2)
    covariance_contribution : ndarray, shape (T,)  (normalised by N^2)
    """
    SI_contribution = beta * SI / (N_GC**2)
    covariance_contribution = (
        2 * beta * local_contribution_S_SI
        - 2 * beta * SI
        - 4 * beta * SIS
        - 2 * beta * SSI
    ) / (N_GC**2)
    return SI_contribution, covariance_contribution


def compute_local_SI_contribution(
    phi_s_k,
    phi_s_k_m,
    phi_i_k_m,
    m_phi_s_k,
    mbar_phi_i_k,
    n_k,
    N_GC,
    mean_k,
    include_infected_endpoint_same_node=False,
):
    """
    Compute the local contribution [<S><[SI]>]_local.

    Each SI edge (kS, kI) is weighted by the probability that a uniformly
    chosen local position around that edge is susceptible. By default the
    infected endpoint itself is not included as a same-node position, because
    it cannot contribute to S[SI] in the labelled-graph product.

    Returns
    -------
    local_contribution : ndarray, shape (T,)  (unnormalized, i.e. not / N^2)
    """
    T, K, _ = phi_s_k_m.shape
    k_vals = np.arange(K)

    # <[SI]> denominator
    SI_denom = np.sum(n_k[None, :] * m_phi_s_k, axis=1)  # (T,)

    # Per-degree SI stub counts
    SI_Sside = n_k[None, :] * m_phi_s_k  # (T, K)
    SI_Iside = n_k[None, :] * mbar_phi_i_k  # (T, K)

    # <[SI]_{kS,kI}> : decompose the SI edge count by endpoint degrees
    SI_kS_kI = np.zeros((T, K, K), dtype=float)
    np.divide(
        SI_Sside[:, :, None] * SI_Iside[:, None, :],
        SI_denom[:, None, None],
        out=SI_kS_kI,
        where=(SI_denom[:, None, None] > 0),
    )

    # Local position factor: probability that a random neighbour of the (kS,kI)
    # edge has degree k
    kS_grid = k_vals[:, None, None]
    kI_grid = k_vals[None, :, None]
    k_grid = k_vals[None, None, :]

    delta_kS_k = (kS_grid == k_grid).astype(float)
    degree_k_stub_frac = (n_k[None, None, :] * k_grid) / (N_GC * mean_k)

    neighbor_to_S = np.maximum((kS_grid - 1) * degree_k_stub_frac, 0.0)
    neighbor_to_I = np.maximum((kI_grid - 1) * degree_k_stub_frac, 0.0)

    local_pos = delta_kS_k + neighbor_to_S + neighbor_to_I  # (K, K, K)
    if include_infected_endpoint_same_node:
        delta_kI_k = (kI_grid == k_grid).astype(float)
        local_pos = local_pos + delta_kI_k

    # Sum over (kS, kI, k)
    local_contribution = np.sum(
        SI_kS_kI[:, :, :, None] * local_pos[None, :, :, :] * phi_s_k[:, None, None, :],
        axis=(1, 2, 3),
    )

    return local_contribution


# ===========================================================================
# === CONFIG =================================================================
# ===========================================================================

beta = 1.0
Kmax = 20  # global degree cutoff used in simulation

sim_ID = "SIsimUNDIRECTED20260603143153"
base_sim = (
    Path("/Users/smorel/Repos/SHAREDsimSIundirected/simulation_outputs/00_sim_SI")
    / sim_ID
)

# SIM 1 settings (N=1000)
base_dir_1 = base_sim / "N1000_k5"
instance_number_1 = 0
N_processes_1 = 1000
t_max_1 = 4
lambda_1 = 5

# SIM 2 settings (N=10000)
base_dir_2 = base_sim / "N10000_k5"
instance_number_2 = 0
N_processes_2 = 10000
t_max_2 = 4


# ===========================================================================
# === SIM 1: LOAD & COMPUTE ==================================================
# ===========================================================================

print("\n=== SIM 1 (N=1000) ===")

g1 = load_graph(base_dir_1 / "Graphs", sim_ID, instance_number_1, Kmax)

print(f"sum_k P(k) = {g1['Pk'].sum():.6f}")
print(f"k_values: {g1['k_values']}")
print(f"max degree in graph: {g1['deg'].max()}")
print(f"total Ekk count: {g1['total_edges']}")
print(f"total wedge count: {g1['total_wedges']}")
print(f"degree counts n_k: {g1['n_k']}")

# Triangle count (as in original)
triangles_1 = count_triangles_edge_list(g1["N_GC"], g1["v1"], g1["v2"])
print(f"number of triangles: {triangles_1}")
print(f"triangles/total_wedges: {triangles_1 / g1['total_wedges']:.6f}")

# --- Load curves ---
d1 = load_curves(base_dir_1 / "Curves", sim_ID, instance_number_1, N_processes_1)

time_grid_1 = d1["time_grid"]
plot_mask_1 = time_grid_1 <= t_max_1

var_s_1 = d1["var_fractions"][:, 0]  # state 0 = S
var_i_1 = d1["var_fractions"][:, 1]  # state 1 = I

# --- phi fields ---
phi_s_k_m_1, phi_i_k_m_1, phi_s_k_1, phi_i_k_1 = compute_phi_fields(
    d1["mean_skm"], d1["mean_ikm"], g1["Pk"]
)

print(
    "max abs phi_s_k_1 + phi_i_k_1 - 1:",
    np.max(np.abs(phi_s_k_1[:, g1["populated"]] + phi_i_k_1[:, g1["populated"]] - 1.0)),
)

# --- m moments ---
m_phi_s_k_1, m_phi_i_k_1, mbar_phi_s_k_1, mbar_phi_i_k_1 = compute_m_moments(
    phi_s_k_m_1, phi_i_k_m_1
)

# --- closure-independent Ekk-phi sums ---
sum_Ekk_diag_phi2_1, sum_Ekk_offdiag_phi2_1, sum_Ekk_full_phi2_1 = compute_Ekk_phi_sums(
    phi_s_k_1, g1["Ekk_diag"], g1["Ekk_offdiag"]
)

# --- cavity closure ---
sum_diag_cav_1, sum_offdiag_cav_1 = compute_cavity_closure(
    phi_s_k_m_1,
    phi_s_k_1,
    mbar_phi_s_k_1,
    mbar_phi_i_k_1,
    g1["Ekk_diag"],
    g1["Ekk_offdiag"],
)

var_binom_1, var_diag_cav_1, var_offdiag_cav_1, var_full_cav_1 = (
    compute_variance_decomposition(
        g1["N_GC"],
        g1["n_k"],
        phi_s_k_1,
        sum_Ekk_diag_phi2_1,
        sum_Ekk_offdiag_phi2_1,
        sum_diag_cav_1,
        sum_offdiag_cav_1,
    )
)

# --- closure B ---
sum_diag_B_1, sum_offdiag_B_1 = compute_closure_B(
    mbar_phi_s_k_1,
    mbar_phi_i_k_1,
    m_phi_s_k_1,
    m_phi_i_k_1,
    g1["Ekk_diag"],
    g1["Ekk_offdiag"],
)

_, var_diag_B_1, var_offdiag_B_1, var_full_B_1 = compute_variance_decomposition(
    g1["N_GC"],
    g1["n_k"],
    phi_s_k_1,
    sum_Ekk_diag_phi2_1,
    sum_Ekk_offdiag_phi2_1,
    sum_diag_B_1,
    sum_offdiag_B_1,
)

# --- straight edge counting ---
SS_1 = 0.5 * np.sum(g1["n_k"][None, :] * mbar_phi_s_k_1, axis=1)
SI_1 = np.sum(g1["n_k"][None, :] * m_phi_s_k_1, axis=1)
SI_1_from_I = np.sum(g1["n_k"][None, :] * mbar_phi_i_k_1, axis=1)
II_1 = 0.5 * np.sum(g1["n_k"][None, :] * m_phi_i_k_1, axis=1)

print("max abs SI_1 - SI_1_from_I:", np.max(np.abs(SI_1 - SI_1_from_I)))
print(
    "max abs SS+SI+II - total_edges:",
    np.max(np.abs(SS_1 + SI_1 + II_1 - g1["total_edges"])),
)

var_full_straight_1 = var_binom_1 + (SS_1 - sum_Ekk_full_phi2_1) / (g1["N_GC"] ** 2)

# --- wedge counts ---
SSS_1, SSI_1, ISI_1, SIS_1, SII_1, III_1 = compute_wedge_counts(
    g1["n_k"], phi_s_k_m_1, phi_i_k_m_1
)

wedge_sum_fraction_1 = (SSS_1 + SSI_1 + ISI_1 + SIS_1 + SII_1 + III_1) / g1[
    "total_wedges"
]
print("max abs(all wedge fractions - 1):", np.max(np.abs(wedge_sum_fraction_1 - 1.0)))

# --- dVar(s)/dt: local SI contribution and closure 1 ---
mean_k_1 = np.sum(g1["n_k"] * np.arange(Kmax + 1)) / g1["N_GC"]

local_SI_1_excluding_endpoint = compute_local_SI_contribution(
    phi_s_k_1,
    phi_s_k_m_1,
    phi_i_k_m_1,
    m_phi_s_k_1,
    mbar_phi_i_k_1,
    g1["n_k"],
    g1["N_GC"],
    mean_k_1,
    include_infected_endpoint_same_node=False,
)

local_SI_1_including_endpoint = compute_local_SI_contribution(
    phi_s_k_1,
    phi_s_k_m_1,
    phi_i_k_m_1,
    m_phi_s_k_1,
    mbar_phi_i_k_1,
    g1["n_k"],
    g1["N_GC"],
    mean_k_1,
    include_infected_endpoint_same_node=True,
)

dVarS_dt_1_excluding_endpoint = compute_dVarS_dt_closure1(
    beta, g1["N_GC"], local_SI_1_excluding_endpoint, SI_1, SIS_1, SSI_1
)
dVarS_dt_1_including_endpoint = compute_dVarS_dt_closure1(
    beta, g1["N_GC"], local_SI_1_including_endpoint, SI_1, SIS_1, SSI_1
)

# Keep downstream plots on the previous default behavior.
local_SI_1 = local_SI_1_excluding_endpoint
dVarS_dt_1 = dVarS_dt_1_excluding_endpoint


# ===========================================================================
# === SIM 2: LOAD & COMPUTE ==================================================
# ===========================================================================

print("\n=== SIM 2 (N=10000) ===")

g2 = load_graph(base_dir_2 / "Graphs", sim_ID, instance_number_2, Kmax)

print(f"sum_k P(k) = {g2['Pk'].sum():.6f}")
print(f"k_values: {g2['k_values']}")
print(f"max degree in graph: {g2['deg'].max()}")
print(f"total Ekk count: {g2['total_edges']}")

d2 = load_curves(base_dir_2 / "Curves", sim_ID, instance_number_2, N_processes_2)

time_grid_2 = d2["time_grid"]
plot_mask_2 = time_grid_2 <= t_max_2

var_s_2 = d2["var_fractions"][:, 0]
var_i_2 = d2["var_fractions"][:, 1]

phi_s_k_m_2, phi_i_k_m_2, phi_s_k_2, phi_i_k_2 = compute_phi_fields(
    d2["mean_skm"], d2["mean_ikm"], g2["Pk"]
)

print(
    "max abs phi_s_k_2 + phi_i_k_2 - 1:",
    np.max(np.abs(phi_s_k_2[:, g2["populated"]] + phi_i_k_2[:, g2["populated"]] - 1.0)),
)

m_phi_s_k_2, m_phi_i_k_2, mbar_phi_s_k_2, mbar_phi_i_k_2 = compute_m_moments(
    phi_s_k_m_2, phi_i_k_m_2
)

sum_Ekk_diag_phi2_2, sum_Ekk_offdiag_phi2_2, sum_Ekk_full_phi2_2 = compute_Ekk_phi_sums(
    phi_s_k_2, g2["Ekk_diag"], g2["Ekk_offdiag"]
)

sum_diag_cav_2, sum_offdiag_cav_2 = compute_cavity_closure(
    phi_s_k_m_2,
    phi_s_k_2,
    mbar_phi_s_k_2,
    mbar_phi_i_k_2,
    g2["Ekk_diag"],
    g2["Ekk_offdiag"],
)

var_binom_2, var_diag_cav_2, var_offdiag_cav_2, var_full_cav_2 = (
    compute_variance_decomposition(
        g2["N_GC"],
        g2["n_k"],
        phi_s_k_2,
        sum_Ekk_diag_phi2_2,
        sum_Ekk_offdiag_phi2_2,
        sum_diag_cav_2,
        sum_offdiag_cav_2,
    )
)

sum_diag_B_2, sum_offdiag_B_2 = compute_closure_B(
    mbar_phi_s_k_2,
    mbar_phi_i_k_2,
    m_phi_s_k_2,
    m_phi_i_k_2,
    g2["Ekk_diag"],
    g2["Ekk_offdiag"],
)

_, var_diag_B_2, var_offdiag_B_2, var_full_B_2 = compute_variance_decomposition(
    g2["N_GC"],
    g2["n_k"],
    phi_s_k_2,
    sum_Ekk_diag_phi2_2,
    sum_Ekk_offdiag_phi2_2,
    sum_diag_B_2,
    sum_offdiag_B_2,
)

SS_2 = 0.5 * np.sum(g2["n_k"][None, :] * mbar_phi_s_k_2, axis=1)
SI_2 = np.sum(g2["n_k"][None, :] * m_phi_s_k_2, axis=1)
II_2 = 0.5 * np.sum(g2["n_k"][None, :] * m_phi_i_k_2, axis=1)

var_full_straight_2 = var_binom_2 + (SS_2 - sum_Ekk_full_phi2_2) / (g2["N_GC"] ** 2)


# ===========================================================================
# === PLOTS ==================================================================
# ===========================================================================

t_max_common = min(t_max_1, t_max_2, time_grid_1.max(), time_grid_2.max())
mask_1_common = time_grid_1 <= t_max_common
mask_2_common = time_grid_2 <= t_max_common

# ============================================================
# Plot: SIM 1 and SIM 2 simulation variances together
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    time_grid_1[mask_1_common],
    var_s_1[mask_1_common],
    linewidth=2,
    label=r"SIM 1: Var[$s(t)$], $N=1000$",
)
plt.plot(
    time_grid_1[mask_1_common],
    var_i_1[mask_1_common],
    linewidth=2,
    label=r"SIM 1: Var[$i(t)$], $N=1000$",
)
plt.plot(
    time_grid_2[mask_2_common],
    var_s_2[mask_2_common],
    linewidth=2,
    linestyle="--",
    label=r"SIM 2: Var[$s(t)$], $N=10000$",
)
plt.plot(
    time_grid_2[mask_2_common],
    var_i_2[mask_2_common],
    linewidth=2,
    linestyle="--",
    label=r"SIM 2: Var[$i(t)$], $N=10000$",
)

plt.axhline(0.0, linestyle=":", linewidth=1)
plt.xlabel(r"$t$")
plt.ylabel(r"simulation variance")
plt.title(r"Simulation variance comparison")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# Plot: dVar(s)/dt from closure 1 (SIM 1)
# ============================================================

k_min_cutoff_1 = int(g1["k_values"][g1["populated"]].min())
k_max_cutoff_1 = int(Kmax)

plot_title_1 = (
    r"Closure 1 for $d\mathrm{Var}(s)/dt$"
    + "\n"
    + rf"$N_{{GC}}={g1['N_GC']}$, "
    + rf"$k_{{\min}}={k_min_cutoff_1}$, "
    + rf"$k_{{\max}}={k_max_cutoff_1}$, "
    + rf"$\lambda={lambda_1}$, "
    + rf"$\beta={beta}$, "
    + rf"ID: {sim_ID}"
)

plt.figure(figsize=(10, 6))
plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_1_excluding_endpoint[plot_mask_1],
    linewidth=3,
    color="tab:blue",
    label=r"closure 1: excluding infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="--",
    color="tab:blue",
    label=r"closure 1: including infected endpoint",
)
plt.axhline(0.0, linestyle=":", linewidth=1.5)
plt.xlabel(r"$t$", fontsize=18)
plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
plt.title(plot_title_1, fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# Plot: closure 1 integrated Var(s) vs simulation Var(s) (SIM 1)
# ============================================================

var_formula_1_excluding_endpoint = var_s_1[0] + cumulative_trapezoid(
    dVarS_dt_1_excluding_endpoint, time_grid_1, initial=0.0
)
var_formula_1_including_endpoint = var_s_1[0] + cumulative_trapezoid(
    dVarS_dt_1_including_endpoint, time_grid_1, initial=0.0
)

# Keep downstream references on the previous default behavior.
var_formula_1 = var_formula_1_excluding_endpoint

plt.figure(figsize=(10, 6))
plt.plot(
    time_grid_1[plot_mask_1],
    var_formula_1_excluding_endpoint[plot_mask_1],
    linewidth=3,
    color="tab:blue",
    label="integrated closure 1: excluding infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    var_formula_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="--",
    color="tab:blue",
    label="integrated closure 1: including infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    var_s_1[plot_mask_1],
    linewidth=3,
    color="tab:orange",
    label="simulation",
)
plt.axhline(0.0, linestyle=":", linewidth=1.5)
plt.xlabel(r"$t$", fontsize=18)
plt.ylabel(r"$\mathrm{Var}(s)$", fontsize=18)
plt.title("Closure 1 integrated vs simulation Var(s)", fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# Plot: closure 1 dVar(s)/dt vs numerical derivative of simulation (SIM 1)
# ============================================================

dVar_s_dt_sim_1 = np.gradient(var_s_1, time_grid_1)

plot_title_comparison_1 = (
    r"Closure 1 vs simulation for $d\mathrm{Var}(s)/dt$"
    + "\n"
    + rf"$N_{{GC}}={g1['N_GC']}$, "
    + rf"$k_{{\min}}={k_min_cutoff_1}$, "
    + rf"$k_{{\max}}={k_max_cutoff_1}$, "
    + rf"$\lambda={lambda_1}$, "
    + rf"$\beta={beta}$, "
    + rf"$N_r={N_processes_1}$, "
    + rf"ID: {sim_ID}"
)

sim_label = (
    r"simulation: numerical $d\mathrm{Var}(s)/dt$, "
    r"$\mathrm{Var}(s)=\frac{1}{N_{GC}^2}\frac{1}{N_r-1}\sum_r(S^{(r)}-\bar{S})^2$"
)

plt.figure(figsize=(10, 6))
plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_1_excluding_endpoint[plot_mask_1],
    linewidth=3,
    color="tab:blue",
    label=r"closure 1: excluding infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="--",
    color="tab:blue",
    label=r"closure 1: including infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    dVar_s_dt_sim_1[plot_mask_1],
    linewidth=3,
    color="tab:orange",
    label=sim_label,
)
plt.axhline(0.0, linestyle=":", linewidth=1.5)
plt.xlabel(r"$t$", fontsize=18)
plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
plt.title(plot_title_comparison_1, fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
#  Plot: SI and Covariance contributions to dVar(s)/dt (closure 1, SIM 1)
# ============================================================
SI_contribution_1_excluding_endpoint, covariance_contribution_1_excluding_endpoint = (
    compute_SI_and_cov_contributions(
        beta, g1["N_GC"], local_SI_1_excluding_endpoint, SI_1, SIS_1, SSI_1
    )
)
SI_contribution_1_including_endpoint, covariance_contribution_1_including_endpoint = (
    compute_SI_and_cov_contributions(
        beta, g1["N_GC"], local_SI_1_including_endpoint, SI_1, SIS_1, SSI_1
    )
)

# Keep downstream references on the previous default behavior.
SI_contribution_1 = SI_contribution_1_excluding_endpoint
covariance_contribution_1 = covariance_contribution_1_excluding_endpoint

plt.figure(figsize=(10, 6))
plt.plot(
    time_grid_1[plot_mask_1],
    SI_contribution_1_excluding_endpoint[plot_mask_1],
    linewidth=3,
    color="tab:blue",
    label=r"SI contribution, excluding infected endpoint: $\beta [SI] / N^2$",
)
plt.plot(
    time_grid_1[plot_mask_1],
    covariance_contribution_1_excluding_endpoint[plot_mask_1],
    linewidth=3,
    color="tab:orange",
    label=r"covariance contribution, excluding infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_1],
    SI_contribution_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="--",
    color="tab:blue",
    label=r"SI contribution, including infected endpoint: $\beta [SI] / N^2$",
)
plt.plot(
    time_grid_1[plot_mask_1],
    covariance_contribution_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="--",
    color="tab:orange",
    label=r"covariance contribution, including infected endpoint",
)
plt.axhline(0.0, linestyle=":", linewidth=1.5)
plt.xlabel(r"$t$", fontsize=18)
plt.ylabel(r"contribution to $d\mathrm{Var}(s)/dt$", fontsize=18)
plt.title(
    r"Contributions to $d\mathrm{Var}(s)/dt$ from closure 1 (SIM 1)"
    + "\n"
    + rf"$N_{{GC}}={g1['N_GC']}$, "
    + rf"$k_{{\min}}={k_min_cutoff_1}$, "
    + rf"$k_{{\max}}={k_max_cutoff_1}$, "
    + rf"$\lambda={lambda_1}$, "
    + rf"$\beta={beta}$, "
    + rf"$N_r={N_processes_1}$, "
    + rf"ID: {sim_ID}",
    fontsize=18,
)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# Plot: closure 1 dVar(s)/dt vs simulation, early time only (SIM 1)
# ============================================================

plot_mask_start_1 = time_grid_1 <= 0.1

plt.figure(figsize=(10, 6))
plt.plot(
    time_grid_1[plot_mask_start_1],
    dVarS_dt_1_excluding_endpoint[plot_mask_start_1],
    linewidth=3,
    color="tab:blue",
    label=r"closure 1: excluding infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_start_1],
    dVarS_dt_1_including_endpoint[plot_mask_start_1],
    linewidth=3,
    linestyle="--",
    color="tab:blue",
    label=r"closure 1: including infected endpoint",
)
plt.plot(
    time_grid_1[plot_mask_start_1],
    dVar_s_dt_sim_1[plot_mask_start_1],
    linewidth=3,
    color="tab:orange",
    label=sim_label,
)
plt.axhline(0.0, linestyle=":", linewidth=1.5)
plt.xlabel(r"$t$", fontsize=18)
plt.ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=18)
plt.title(plot_title_comparison_1 + " [early time]", fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# Combined Plot for notes
# ============================================================

# LaTeX preamble
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
)

fig = plt.figure(figsize=(12, 10))
gs = fig.add_gridspec(
    2,
    2,
    height_ratios=[1, 1],
    hspace=0.3,
)

# --- Closure 1 Var(s) comparison ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(
    time_grid_1[plot_mask_1],
    var_formula_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:blue",
    label="integrated closure 1",
)
ax1.plot(
    time_grid_1[plot_mask_1],
    var_s_1[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:orange",
    label="simulation",
)
ax1.axhline(0.0, linestyle=":", linewidth=1.5)
ax1.set_xlabel(r"$t$", fontsize=14)
ax1.set_ylabel(r"$\mathrm{Var}(s)$", fontsize=14)
ax1.set_title("Closure 1 integrated vs simulation Var(s)", fontsize=14)
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.3)

# --- Closure 1 dVar(s)/dt comparison ---
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(
    time_grid_1[plot_mask_1],
    dVarS_dt_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:blue",
    label=r"closure 1",
)
ax2.plot(
    time_grid_1[plot_mask_1],
    dVar_s_dt_sim_1[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:orange",
    label="simulation (numerical derivative)",
)
ax2.axhline(0.0, linestyle=":", linewidth=1.5)
ax2.set_xlabel(r"$t$", fontsize=14)
ax2.set_ylabel(r"$d\mathrm{Var}(s)/dt$", fontsize=14)
ax2.set_title("Closure 1 vs simulation for $d\mathrm{Var}(s)/dt$", fontsize=14)
ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.3)

# --- SI and covariance contributions ---
ax3 = fig.add_subplot(gs[1, :])
ax3.plot(
    time_grid_1[plot_mask_1],
    SI_contribution_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:blue",
    label=r"SI contribution: $\beta [SI] / N^2$",
)
ax3.plot(
    time_grid_1[plot_mask_1],
    covariance_contribution_1_including_endpoint[plot_mask_1],
    linewidth=3,
    linestyle="-",
    color="tab:orange",
    label=r"covariance contribution",
)
ax3.axhline(0.0, linestyle=":", linewidth=1.5)
ax3.set_xlabel(r"$t$", fontsize=14)
ax3.set_ylabel(r"contribution to $d\mathrm{Var}(s)/dt$", fontsize=14)
ax3.set_title(
    r"Contributions to $d\mathrm{Var}(s)/dt$ from closure 1"
    # + "\n"
    # + rf"$N_{{GC}}={g1['N_GC']}$, "
    # + rf"$k_{{\min}}={k_min_cutoff_1}$, "
    # + rf"$k_{{\max}}={k_max_cutoff_1}$, "
    # + rf"$\lambda={lambda_1}$, "
    # + rf"$\beta={beta}$, "
    # + rf"$N_r={N_processes_1}$, "
    # + rf"ID: {sim_ID}",
    # fontsize=14,
)
ax3.legend(fontsize=12)
ax3.grid(True, alpha=0.3)

text_labels = ["(a)", "(b)", "(c)"]
for i, ax in enumerate(fig.axes):
    ax.text(
        -0.1,
        1.05,
        text_labels[i],
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="top",
        ha="right",
    )

plt.tight_layout()
# plt.savefig("closure1_si_results.pdf")

plt.show()
