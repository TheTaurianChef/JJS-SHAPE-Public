# Part 2: the champion field D = 163 as a stand-in for a Siegel character. How long does chi copy the wall's coin?
import numpy as np, numba
a = np.load("experiments/siegel_L1.npy"); Ds, hs, L1 = a[:, 0].astype(int), a[:, 1], a[:, 2]
print("best (smallest) L(1,chi) * log D in each range of D -- a Siegel zero would make this sink toward 0:")
for lo in (10, 100, 1000, 10**4, 10**5):
    s = (Ds >= lo) & (Ds < lo * 10); i = np.argmin(L1[s] * np.log(Ds[s]))
    print(f"   D in [{lo}, {lo*10}): D = {Ds[s][i]}, h = {int(hs[s][i])}, L(1,chi) log D = {(L1[s]*np.log(Ds[s]))[i]:.3f}")
@numba.njit
def build(N):
    spf = np.zeros(N + 1, np.int32); lam = np.zeros(N + 1, np.int8); lam[1] = 1
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0: spf[j] = i
        lam[i] = -lam[i // spf[i]]
    return lam
def kron(D, N):  # chi(n) = (-D / n) for D = 163 prime: = Legendre (n / 163) by reciprocity (since -163 = 1 mod 4)
    q = D; leg = np.zeros(q, np.int8); leg[(np.arange(1, q)**2) % q] = 1; leg[leg == 0] = -1; leg[0] = 0
    return leg[np.arange(N + 1) % q]
N = 10**7; lam = build(N + 2); chi = kron(163, N + 2)
P = 200; ps = [p for p in range(2, P) if all(p % d for d in range(2, int(p**.5) + 1))]
print("chi_-163 on the primes:", "".join("-" if chi[p] == -1 else ("+" if chi[p] == 1 else "0") for p in ps), "(primes 2..199)")
print("first prime where chi = +1:", next(p for p in ps if chi[p] == 1))
n = np.arange(1, N + 1); ok = (n % 163) != 0
for X in (10**2, 10**3, 10**4, 10**5, 10**6, 10**7):
    s = ok[:X]; agree = np.mean(lam[1:X + 1][s] == chi[1:X + 1][s])
    print(f"   up to {X:>9d}: chi agrees with the wall's coin on {agree*100:5.1f}% of n")
q = 163; per = sum(int(chi[k]) * int(chi[k + 2]) for k in range(q))
tl = int(np.sum(lam[1:N - 1].astype(np.int64) * lam[3:N + 1])); tc = int(np.sum(chi[1:N - 1].astype(np.int64) * chi[3:N + 1]))
print(f"twin coin sum to 1e7: wall {tl:+d};  chi copy {tc:+d} (one period of 163 gives exactly {per:+d}: a character sum, computable)")
