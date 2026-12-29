# Let the wall's copies talk (Jason's pry bar, 29 Dec 2026).
# Copy at prime p: the twin question on multiples of p, C_p = sum_{n<=N, p|n} lam(n) lam(n+2p)  (= S2(N/p) exactly).
# If the wall can't hear "p divides n", C_p should equal 1/p of the full shift-2p sum, up to chance (~ sqrt(N/p)).
# Defect z_p = (C_p - S_{2p}(N)/p) / sqrt(N/p). Control: same with a fair random coin.
import numpy as np, numba, sys, time
sys.path.insert(0, "experiments")

@numba.njit(cache=True)
def liouville(N):
    spf = np.zeros(N + 1, np.int32); lam = np.zeros(N + 1, np.int8); lam[1] = 1
    primes = np.empty(6_000_000, np.int32); k = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            spf[i] = i; primes[k] = i; k += 1
        j = 0
        while j < k and primes[j] <= spf[i] and i * primes[j] <= N:
            spf[i * primes[j]] = primes[j]; j += 1
        lam[i] = -lam[i // spf[i]]
    return lam, primes[:k]

@numba.njit(cache=True)
def defects(lam, ps, N):
    out = np.empty((len(ps), 3))
    for t in range(len(ps)):
        p = ps[t]; full = 0; cp = 0
        for n in range(1, N + 1):
            v = lam[n] * lam[n + 2 * p]; full += v
            if n % p == 0: cp += v
        out[t, 0] = p; out[t, 1] = cp; out[t, 2] = full
    return out

N = 10**8
lam, primes = liouville(N + 30000)
rng = np.random.default_rng(1)
fake = rng.choice(np.array([-1, 1], np.int8), N + 30000)
ps = primes[primes < 10000][::12][:100]  # 100 primes spread 2..~10^4
for name, coin in (("wall", lam),):
    t = time.time(); d = defects(coin, ps, N)
    z = (d[:, 1] - d[:, 2] / d[:, 0]) / np.sqrt(N / d[:, 0])
    # the averaged pry bar: sum over p of 1/p * copy, against chance
    w = 1 / d[:, 0]; A = np.sum(w * d[:, 1] / (N / d[:, 0])) / np.sum(w)
    print(f"{name}: defects z_p over {len(ps)} primes: mean {z.mean():+.3f}, spread {z.std():.3f}, max|z| {abs(z).max():.2f};"
          f" averaged copy density {A:+.2e}  ({time.time()-t:.0f}s)")
    np.save(f"experiments/copiestalk_{name.split()[0]}.npy", np.c_[d, z])

# FAIR CONTROL: a random COMPLETELY MULTIPLICATIVE coin (random sign per prime) has the same self-copy as the wall.
@numba.njit(cache=True)
def randmult(N, seed):
    np.random.seed(seed)
    spf = np.zeros(N + 1, np.int32); f = np.zeros(N + 1, np.int8); f[1] = 1
    primes = np.empty(6_000_000, np.int32); k = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            spf[i] = i; primes[k] = i; k += 1
            f[i] = 1 if np.random.random() < 0.5 else -1
        else:
            f[i] = f[spf[i]] * f[i // spf[i]]
        j = 0
        while j < k and primes[j] <= spf[i] and i * primes[j] <= N:
            spf[i * primes[j]] = primes[j]; j += 1
    return f
for seed in range(1, 16):
    coin = randmult(N + 30000, seed); d = defects(coin, ps, N)
    z = (d[:, 1] - d[:, 2] / d[:, 0]) / np.sqrt(N / d[:, 0])
    print(f"random multiplicative coin #{seed}: mean {z.mean():+.3f}, spread {z.std():.3f}, rms {np.sqrt((z**2).mean()):.3f}, max|z| {abs(z).max():.2f}")
