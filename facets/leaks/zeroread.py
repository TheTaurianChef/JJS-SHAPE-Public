"""Reading a zero's order from the primes (Jason Viera Sr., 2026-12-17: his sum with sigma as a dial and
"second order, twice", aimed at the zeros).

Smoothed prime sum S_X(s) = sum_n Lambda(n) n^(-s) e^(-n/X). Explicit formula (Mellin of e^(-u)):
  S_X(s) = -zeta'/zeta(s) + Gamma(1-s) X^(1-s) - sum_rho m_rho Gamma(rho-s) X^(rho-s) + small.
At s = rho0 + delta, the rho0 terms give m (X^(-delta) - 1)/delta -> -m log X as delta -> 0.
So sitting ON a zero, Re S_X ~ -m log X + (noise from the other zeros, size ~ log gamma);
sitting BETWEEN zeros, nothing grows with log X. Estimate m_est = -Re S_X / log X at the zero and at the midpoint.
How big must X be (as a power of the height, X = gamma^a) before "on" and "between" separate?
Order k stacking (zeta^k, the "twice" part) multiplies every Lambda by k: m_est scales by k, separation cost unchanged.
Usage: python3 zeroread.py"""
import json, numpy as np, mpmath as mp
mp.mp.dps = 20
targets = {100: 29, 1000: 649, 10000: 10142, 100000: 137053}  # approx index of a zero near that height
A = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
Nmax = int(10 * max(h ** max(A) for h in (100, 1000, 10000)))  # cap at height 1e4 for a = 1.5
Nmax = min(Nmax, 4 * 10 ** 7)
sv = np.ones(Nmax + 1, bool); sv[:2] = False
for q in range(2, int(Nmax ** .5) + 1):
    if sv[q]: sv[q*q::q] = False
ps = np.nonzero(sv)[0]
n, L = [], []
for p in ps:
    q = int(p)
    while q <= Nmax: n.append(q); L.append(np.log(p)); q *= int(p)
n = np.array(n, float); L = np.array(L); o = np.argsort(n); n, L = n[o], L[o]; ln = np.log(n)
print(f"prime powers up to {Nmax:.2e}: {len(n)}")
out = []
for h, k0 in targets.items():
    for k in range(k0, k0 + 4):
        g0 = float(mp.im(mp.zetazero(k))); g1 = float(mp.im(mp.zetazero(k + 1)))
        for where, g in (("on", g0), ("between", (g0 + g1) / 2)):
            row = {"height": h, "k": k, "where": where, "gamma": g}
            for a in A:
                X = g ** a
                if 10 * X > Nmax: continue
                m = n <= 12 * X
                S = np.sum(L[m] * np.exp(-n[m] / X) * np.exp(-(0.5 + 1j * g) * ln[m]))
                row[str(a)] = float(-S.real / np.log(X))
            out.append(row)
print(f"\nm_est = -Re S_X / log X with X = gamma^a  (true order: 1 on a zero, 0 between)")
print(f"{'height':>7} {'where':>8} " + " ".join(f"a={a:<5}" for a in A))
for h in targets:
    for where in ("on", "between"):
        rs = [r for r in out if r["height"] == h and r["where"] == where]
        cells = []
        for a in A:
            v = [r[str(a)] for r in rs if str(a) in r]
            cells.append(f"{np.mean(v):5.2f}±{np.std(v):.2f}" if v else "   --    ")
        print(f"{h:7d} {where:>8} " + " ".join(f"{c:>8}" for c in cells))
json.dump(out, open("zeroread.json", "w"), indent=1)
