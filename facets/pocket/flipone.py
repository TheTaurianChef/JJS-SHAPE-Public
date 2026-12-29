# Flip one prime's sign in the wall; how much does the twin sum lean on it? (Jason Viera Sr., 29 Dec 2026)
# Flipping q (q -> +1) multiplies lambda(n) by (-1)^{v_q(n)}. The twin sum changes by -2*D_q,
# D_q = sum of lambda(n)lambda(n+2) over n with v_q(n)+v_q(n+2) odd.  z_q = D_q / sqrt(#such n).
import numpy as np, numba, time

@numba.njit(cache=True)
def coin(N, seed):
    # seed < 0: the wall (every prime -1); else random sign per prime, completely multiplicative
    if seed >= 0: np.random.seed(seed)
    spf = np.zeros(N + 1, np.int32); f = np.zeros(N + 1, np.int8); f[1] = 1
    primes = np.empty(6_000_000, np.int32); k = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            spf[i] = i; primes[k] = i; k += 1
            f[i] = -1 if seed < 0 else (1 if np.random.random() < 0.5 else -1)
        else:
            f[i] = f[spf[i]] * f[i // spf[i]]
        j = 0
        while j < k and primes[j] <= spf[i] and i * primes[j] <= N:
            spf[i * primes[j]] = primes[j]; j += 1
    return f, primes[:k]

@numba.njit(cache=True)
def val(n, q):
    v = 0
    while n % q == 0: n //= q; v += 1
    return v

@numba.njit(cache=True)
def lean(f, qs, N):
    out = np.zeros((len(qs), 3))
    for t in range(len(qs)):
        q = qs[t]; D = 0; c = 0
        if q == 2:
            for n in range(2, N + 1, 2):
                if (val(n, 2) + val(n + 2, 2)) % 2 == 1: D += f[n] * f[n + 2]; c += 1
        else:
            for m in range(q, N + 3, q):           # m = n or m = n+2 is the multiple of q
                if val(m, q) % 2 == 1:
                    if m <= N: D += f[m] * f[m + 2]; c += 1
                    if m - 2 >= 1 and m - 2 <= N: D += f[m - 2] * f[m]; c += 1
        out[t, 0] = q; out[t, 1] = D; out[t, 2] = c
    return out

if __name__ == "__main__":
    N = 10**8
    for name, seed in (("wall", -1), ("rand1", 1), ("rand2", 2), ("rand3", 3)):
        t = time.time(); f, primes = coin(N + 10, seed)
        qs = primes[primes < 10**6].astype(np.int64)
        r = lean(f, qs, N); z = r[:, 1] / np.sqrt(r[:, 2])
        np.save(f"experiments/flipone_{name}.npy", np.c_[r, z])
        print(name, f"{len(qs)} primes, rms z {np.sqrt((z**2).mean()):.3f}, mean z {z.mean():+.3f}, top |z|:",
              [(int(r[i, 0]), round(float(z[i]), 2)) for i in np.argsort(-abs(z))[:6]], f"{time.time()-t:.0f}s", flush=True)
