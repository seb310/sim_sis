import numpy as np
from scipy.special import factorial, comb

kmin = 1
kmax = 3

Ek = 2
N = 1000

float_dtype = np.float64

kv = np.arange(kmin, kmax + 1)
Pk = Ek**kv / factorial(kv) * np.exp(-Ek)
Pk /= Pk.sum()
Pk = Pk.astype(float_dtype)
K = len(kv)

# number of nodes of degree k
n_k = N * Pk

# number of stubs coming from degree-k nodes
stubs_k = kv * n_k

# total number of stubs
M = np.sum(stubs_k)

Ekk = np.zeros((K, K), dtype=float_dtype)

for a in range(K):
    for b in range(K):

        if a == b:
            # same degree class: E_{k,k}
            Ekk[a, b] = stubs_k[a] * (stubs_k[a] - 1) / (2 * (M - 1))
        else:
            # different degree classes: E_{k,k'}
            Ekk[a, b] = stubs_k[a] * stubs_k[b] / (M - 1)

print(Ekk)