# The wall's coin: lambda(n) = (-1)^Omega(n). Jason, 29 Dec 2026: "let the wall break itself".
import numpy as np, numba, sys, time

@numba.njit(cache=True)
def liouville(N):
    spf = np.zeros(N + 1, np.int32)
    lam = np.zeros(N + 1, np.int8)
    lam[1] = 1
    primes = np.empty(6_000_000, np.int32); k = 0
    for i in range(2, N + 1):
        if spf[i] == 0:
            spf[i] = i; primes[k] = i; k += 1
        j = 0
        while j < k and primes[j] <= spf[i] and i * primes[j] <= N:
            spf[i * primes[j]] = primes[j]; j += 1
        lam[i] = -lam[i // spf[i]]
    return lam

@numba.njit(cache=True)
def shiftsum(lam, h, X):
    s = 0
    for n in range(1, X - h + 1):
        s += lam[n] * lam[n + h]
    return s

@numba.njit(cache=True)
def twin_on_multiples(lam, p, X):
    # sum over m = p*n of lambda(m)lambda(m+2p) = sum lambda(n)lambda(n+2) for n <= X/p  (the wall's self-copy)
    s = 0
    n = 1
    while p * n + 2 * p <= X:
        s += lam[p * n] * lam[p * n + 2 * p]; n += 1
    return s

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10**8
t = time.time(); lam = liouville(N + 1000); print("built", N, round(time.time() - t, 1), "s")
print("x, S2(x), S2/sqrt(x), S2/x")
for e in range(4, 9):
    for c in (1, 3):
        X = c * 10**e
        if X > N: break
        s = shiftsum(lam, 2, X); print(X, s, round(s / X**0.5, 2), f"{s/X:.2e}")
# self-copy check + shifts
X = N
print("shift h, S_h(N)/N  (even shifts vs odd shifts)")
for h in (1, 2, 3, 4, 6, 10, 14, 22, 26, 30):
    print(h, f"{shiftsum(lam, h, X)/X:+.2e}")
print("self-copy: twin sum on n<=N/p (direct) vs read off multiples of p at shift 2p")
for p in (3, 5, 7, 11, 101):
    a = shiftsum(lam, 2, N // p - 2); b = twin_on_multiples(lam, p, N)
    print(p, a, b)
