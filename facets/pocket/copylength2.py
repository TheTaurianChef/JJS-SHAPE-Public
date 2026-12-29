# Jason: track the pattern over the first 100 primes. And the rule in plain numbers. (29 Dec 2026)
import numpy as np, numba
P = []; k = 2
while len(P) < 100:
    if all(k % d for d in range(2, int(k**.5) + 1)): P.append(k)
    k += 1
def chi(D, p):
    if D % p == 0: return 0
    if p == 2: return 1 if (-D) % 8 == 1 else (-1 if (-D) % 8 == 5 else 0)
    return 1 if pow((-D) % p, (p - 1) // 2, p) == 1 else -1
print(f"first 100 primes (2 .. {P[-1]}); '-' = copies the wall (chi = -1), '+' = breaks it, '0' = divides D")
for D in (163, 67, 43, 427, 403):
    s = "".join({-1: "-", 1: "+", 0: "0"}[chi(D, p)] for p in P)
    wrong = sum(2 / p for p in P if chi(D, p) == 1)
    print(f"D={D:4d}: {s[:50]}\n        {s[50:]}   breaks: {s.count('+')}/100, cost sum 2/p over breaks = {wrong:.3f}")
@numba.njit
def leastsplit(Dmax, ps):
    best = np.zeros(Dmax + 1, np.int64)
    for D in range(3, Dmax + 1):
        for p in ps:
            if D % p == 0: continue
            if p == 2:
                v = 1 if (Dmax * 8 - D) % 8 == 1 else (-1 if (Dmax * 8 - D) % 8 == 5 else 0)
            else:
                r = 1; b = (-D) % p; e = (p - 1) // 2
                while e:
                    if e & 1: r = r * b % p
                    b = b * b % p; e >>= 1
                v = 1 if r == 1 else -1
            if v == 1: best[D] = p; break
    return best
ps = np.array([p for p in range(2, 3000) if all(p % d for d in range(2, int(p**.5) + 1))])
ls = leastsplit(10**6, ps)
# fundamental discriminants only
fund = np.load("experiments/siegel_L1.npy")[:, 0].astype(int)
v = ls[fund]; i = np.argsort(-v)[:6]
print("\nlongest runs of copying at the start (least prime where chi = +1), all fundamental -D with D <= 10^6:")
for j in i: print(f"   D = {fund[j]}: copies every prime below {v[j]}")
C2 = 0.6601618158
print("\nTHE RULE in plain numbers (twins forced while the copy's mistakes cost less than the twins weigh):")
print("   sum over primes p <= x where chi breaks the copy, of 2/p  <  2 * tau(x) = 4 C2 / log^2 x")
for x in (10**3, 10**6, 10**9, 10**12):
    t = 4 * C2 / np.log(x)**2; print(f"   x = 1e{int(np.log10(x)):2d}: budget {t:.4f} -> the FIRST break must come after p ~ {2/t:,.0f}, and almost none after")
