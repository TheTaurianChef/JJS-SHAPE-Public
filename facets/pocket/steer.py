# Jason's rank-steered signs: w(n) = sum_{d|n, d<=D} mu(d) log(D/d) / log D,  D = N^theta.  (29 Dec 2026)
import numpy as np, numba
@numba.njit(cache=True)
def basics(N):
    spf = np.zeros(N + 1, np.int32); mu = np.ones(N + 1, np.int8); om = np.zeros(N + 1, np.int8); mu[0] = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0: spf[j] = i
    for i in range(2, N + 1):
        p = spf[i]; m = i // p; om[i] = om[m] + 1
        mu[i] = 0 if m % p == 0 else -mu[m]
    return spf, mu, om
@numba.njit(cache=True)
def steer(N, D, mu):
    w = np.zeros(N + 3); L = np.log(D)
    for d in range(1, D + 1):
        if mu[d] != 0:
            c = mu[d] * np.log(D / d) / L
            for m in range(d, N + 3, d): w[m] += c
    return w
N = 10**7
spf, mu, om = basics(N + 2)
isp = (om == 1)
n = np.arange(N + 3)
twin = isp[3:N + 1] & isp[5:N + 3]           # n = 3..N, n and n+2 prime
bal = (om == 2) & (spf.astype(np.int64) ** 2 > n[:len(om)] // 4)  # pq with smaller factor > sqrt(n)/2 (very balanced)
print("theta   D        steered twin sum   from true twins   share   score: prime / balanced pq / other (mean |w|)")
for th in (0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0):
    D = int(round(N ** th)); w = steer(N, D, mu)
    prod = w[3:N + 1] * w[5:N + 3]; T = prod.sum(); Tt = prod[twin].sum()
    big = n[:N + 1] > D
    sp = w[:N + 1][isp[:N + 1] & big].mean(); sb = w[:N + 1][bal[:N + 1] & big].mean() if (bal[:N + 1] & big).any() else np.nan
    so = np.abs(w[:N + 1][(~isp[:N + 1]) & (~bal[:N + 1]) & big]).mean()
    print(f"{th:5.2f} {D:9d} {T:16.0f} {Tt:16.0f} {Tt/T:8.3f}     {sp:.3f} / {sb:.3f} / {so:.3f}", flush=True)
print("true twin pairs to 1e7:", int(twin.sum()))
