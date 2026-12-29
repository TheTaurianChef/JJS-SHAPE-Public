# Is the mod-3 sign signal Chebyshev's bias leaking through? Make the formula exact at small primes using the actual q's.
import numpy as np
NMAX = 10**8
isp = np.ones(NMAX + 1, bool); isp[:2] = False
for i in range(2, int(NMAX**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
P = np.nonzero(isp)[0]
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:2000000]])
SMALL = (3, 5, 7, 11, 13)
def rows(N, exact):
    z = int(round(N ** (1/3))); o = []
    for p in P[(P > z) & (P <= int(N**0.5))]:
        qs = P[(P >= p) & (P <= N // p)]; m = p * qs - 2
        c = 2 * C2 * (p - 1) / (p - 2) * np.ones(len(qs))
        if exact:
            for l in SMALL:  # replace the averaged local factor l(l-2)/(l-1)^2 by the exact one for this q
                # averaged: given q prime (q != 0 mod l), P(l does not divide m) = (l-2)/(l-1); relative to 1-1/l that is the
                # factor l(l-2)/(l-1)^2 already inside C2. Exact for this q: 1{l does not divide m} / (1-1/l).
                c = c / (l * (l - 2) / (l - 1)**2) * np.where(m % l == 0, 0.0, l / (l - 1))
        o.append((p, isp[m].sum(), np.sum(c / np.log(m))))
    return np.array(o, float)

for exact in (False, True):
    o = rows(NMAX, exact); p = o[:, 0].astype(int); r = o[:, 1] - o[:, 2]
    print(("EXACT at 3,5,7,11,13" if exact else "averaged (sharp)"), f"total miss {r.sum():+.1f}")
    for mm in (3, 12, 24, 30):
        cls = p % mm; chi = sum(r[cls == c].sum()**2 / (r[cls == c]**2).sum() for c in np.unique(cls)); k = len(np.unique(cls))
        means = {int(c): round(float(r[cls == c].sum()), 1) for c in np.unique(cls)} if mm == 3 else ""
        print(f"   mod {mm:2d}: chi2 {chi:5.1f} (chance ~{k})  {means}")

# THE WAY UP, densely: miss(N) with the exact formula, 100 sizes from 10^6 to 10^8, then listen for the zeta zeros' rhythm
import sys
if len(sys.argv) > 1:
    Ns = np.unique(np.round(np.logspace(6, 8, 100)).astype(int)); res = []
    for N in Ns:
        o = rows(N, True); r = o[:, 1] - o[:, 2]; res.append((N, r.sum(), np.sqrt((r**2).sum())))
    res = np.array(res); np.save("experiments/wayup_dense.npy", res)
    x = np.log(res[:, 0]); u = res[:, 1] / res[:, 2]
    print("dense way up: units at sizes", [round(float(v), 2) for v in u[::10]])
    gam = np.linspace(2, 60, 581); pw = np.array([abs(np.sum(u * np.exp(-1j * g * x)))**2 / len(u) for g in gam])
    top = gam[np.argsort(-pw)[:6]]; print("strongest rhythms (in log N):", np.round(np.sort(top), 1))
    # baseline: shuffle-free check -- a random walk in N has most power at low frequency; compare power at the zeros
    for g0 in (14.13, 21.02, 25.01, 30.42):
        i = np.argmin(abs(gam - g0)); print(f"   power at {g0}: {pw[i]:.2f}  (median over 10-60: {np.median(pw[gam > 10]):.2f})")
    np.save("experiments/wayup_power.npy", np.c_[gam, pw])
