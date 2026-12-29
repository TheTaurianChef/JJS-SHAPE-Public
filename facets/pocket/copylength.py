# How long must a character copy the wall's coin to force twins? (Jason Viera Sr., 29 Dec 2026)
import numpy as np, numba
@numba.njit
def build(N):
    spf = np.zeros(N + 1, np.int32); lam = np.zeros(N + 1, np.int8); lam[1] = 1
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0: spf[j] = i
        lam[i] = -lam[i // spf[i]]
    return lam, spf
N = 10**7; lam, spf = build(N + 2); C2 = 0.6601618158
primes = np.nonzero(spf[2:] == np.arange(2, N + 3))[0] + 2
def kron(D, n):  # Kronecker symbol (-D / n) for fundamental -D, via quadratic residues mod 4D (periodic)
    q = 4 * D; x = np.arange(q); tab = np.zeros(q, np.int8)
    # chi(n) = product over primes p | n of chi(p); chi(p) = Legendre(-D, p) for odd p not dividing D, chi(2) from -D mod 8
    return None
def chi_table(D, N):
    # completely multiplicative chi built from its values on primes
    chi = np.zeros(N + 1, np.int8); chi[1] = 1
    cp = {}
    for p in primes[primes <= N]:
        p = int(p)
        if D % p == 0: v = 0
        elif p == 2: v = 1 if (-D) % 8 == 1 else (-1 if (-D) % 8 == 5 else 0)
        else: v = 1 if pow((-D) % p, (p - 1) // 2, p) == 1 else -1
        cp[p] = v
    vals = np.array([cp.get(int(p), 0) for p in range(N + 1)], dtype=np.int8) if False else None
    return cp
@numba.njit
def mult(N, spf, pv):
    chi = np.zeros(N + 1, np.int8); chi[1] = 1
    for i in range(2, N + 1): chi[i] = pv[spf[i]] * chi[i // spf[i]]
    return chi
X = [10**k for k in range(2, 8)]
print("RULE: twins forced while delta(x) < tau(x) = 2 C2 / log^2 x")
for D in (163, 67, 43, 427, 403, 19, 1555):
    cp = chi_table(D, N); pv = np.zeros(N + 3, np.int8)
    for p, v in cp.items(): pv[p] = v
    chi = mult(N + 2, spf, pv)
    first_plus = next(p for p in sorted(cp) if cp[p] == 1)
    row = []
    for x in X:
        ok = chi[1:x + 1] != 0; d = np.mean(lam[1:x + 1][ok] != chi[1:x + 1][ok])
        ps = primes[primes <= x]; M = np.prod([(1 - 1 / p) / (1 + cp[int(p)] / p) for p in ps if cp[int(p)] != 0])
        row.append(f"x=1e{int(np.log10(x))}: delta {d:.3f} (pred {(1-M)/2:.3f}) vs tau {2*C2/np.log(x)**2:.3f}")
    print(f"D = {D:5d} (first prime with chi = +1: {first_plus}):"); print("   " + "\n   ".join(row))
