# Jason's rank: r(n) = log(largest prime factor)/log n. Split the twin sum by rank. (29 Dec 2026)
import numpy as np, numba, time
@numba.njit(cache=True)
def build(N, seed):
    if seed >= 0: np.random.seed(seed)
    spf = np.zeros(N + 1, np.int32); f = np.zeros(N + 1, np.int8); f[1] = 1
    big = np.zeros(N + 1, np.int32); big[1] = 1; om = np.zeros(N + 1, np.int8)
    primes = np.empty(6_000_000, np.int32); k = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            spf[i] = i; primes[k] = i; k += 1; big[i] = i; om[i] = 1
            f[i] = -1 if seed < 0 else (1 if np.random.random() < 0.5 else -1)
        else:
            m = i // spf[i]; f[i] = f[spf[i]] * f[m]; om[i] = om[m] + 1
            big[i] = big[m] if big[m] > spf[i] else spf[i]
        j = 0
        while j < k and primes[j] <= spf[i] and i * primes[j] <= N:
            spf[i * primes[j]] = primes[j]; j += 1
    return f, big, om, spf
@numba.njit(cache=True)
def split(f, big, om, spf, N, nb):
    S = np.zeros(nb + 3); C = np.zeros(nb + 3)
    for n in range(3, N + 1):
        v = f[n] * f[n + 2]
        if om[n] == 1: b = nb                        # prime
        elif om[n] == 2 and spf[n] ** 3 > n: b = nb + 1   # balanced semiprime: both factors > n^(1/3)
        else:
            r = np.log(big[n]) / np.log(n); b = min(int(r * nb), nb - 1)
        S[b] += v; C[b] += 1
        if om[n] == 2: S[nb + 2] += v; C[nb + 2] += 1    # all semiprimes
    return S, C
if __name__ == "__main__":
    N = 10**8; nb = 10
    labels = [f"r {i/nb:.1f}-{(i+1)/nb:.1f}" for i in range(nb)] + ["PRIMES", "balanced pq", "all pq"]
    res = {}
    for name, seed in (("wall", -1),) + tuple((f"rand{s}", s) for s in range(1, 9)):
        t = time.time(); f, big, om, spf = build(N + 10, seed); S, C = split(f, big, om, spf, N, nb)
        res[name] = S / np.sqrt(C); print(name, f"{time.time()-t:.0f}s", flush=True)
    R = np.array([res[f"rand{s}"] for s in range(1, 9)])
    print(f"{'bin':14s} {'count':>11s} {'wall sum':>9s} {'wall z':>8s}   random coins z (8): spread")
    for i, l in enumerate(labels):
        print(f"{l:14s} {int(C[i]):11d} {int(res['wall'][i]*np.sqrt(C[i])):9d} {res['wall'][i]:8.2f}   rand rms {np.sqrt((R[:,i]**2).mean()):6.2f}  [{R[:,i].min():+.1f} .. {R[:,i].max():+.1f}]")
