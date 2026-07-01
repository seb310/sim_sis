import time
from graph_un import *


N_vertices_0 = 100000
lam_0 = 20
kmin_0 = 9
kmax_0 = 100

start = time.perf_counter()

v1, v2 = generate_undirected_poisson_graph(
    N_vertices=N_vertices_0,
    lam=lam_0,
    kmin=kmin_0,
    kmax=kmax_0,
    n_iter=100
)

end = time.perf_counter()

print("elapsed =", end - start, "seconds")

# Check duplicate edges
edges = np.column_stack((v1, v2))
unique_edges = np.unique(edges, axis=0)

print("edges:", len(edges))
print("unique edges:", len(unique_edges))
print("double edges:", len(edges) - len(unique_edges))

# Check self-loops
print("self-loops:", np.sum(v1 == v2))

# check degrees


deg = np.zeros(N_vertices_0, dtype=np.int64)

np.add.at(deg, v1, 1)
np.add.at(deg, v2, 1)

print("min degree:", deg.min())
print("max degree:", deg.max())
print("mean degree:", deg.mean())
print("sum degree:", deg.sum())
print("2 * edges:", 2 * len(v1))

k_vals, counts = np.unique(deg, return_counts=True)

print("\nEmpirical degree distribution:")
for k, c in zip(k_vals, counts):
    print(f"k={k:2d}, count={c:4d}, P(k)={c / N_vertices_0:.4f}")



# comparison with truncated Poisson distribution



print("Any degrees below kmin?", np.any(deg < kmin_0))
print("Any degrees above kmax?", np.any(deg > kmax_0))

ks = np.arange(kmin_0, kmax_0 + 1)

log_fact = np.array([
    np.sum(np.log(np.arange(1, k + 1))) if k > 1 else 0.0
    for k in ks
])

log_p = ks * np.log(lam_0) - lam_0 - log_fact
p_theory = np.exp(log_p - log_p.max())
p_theory = p_theory / p_theory.sum()

print("\nEmpirical vs theoretical:")
for k, p in zip(ks, p_theory):
    empirical = np.mean(deg == k)
    print(f"k={k:2d}, empirical={empirical:.4f}, theory={p:.4f}")

# plot for comparison
import matplotlib.pyplot as plt

plt.figure()
plt.bar(k_vals, counts / N_vertices_0, alpha=0.6, label="empirical")
plt.plot(ks, p_theory, "o-", label="truncated Poisson")
plt.xlabel("degree k")
plt.ylabel("P(k)")
plt.legend()
plt.show()

