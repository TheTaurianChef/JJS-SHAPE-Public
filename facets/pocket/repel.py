# What is the 0.60? Row variance / mean for real primes vs model primes. (Jason Viera Sr., 29 Dec 2026)
import numpy as np, sys, time
N = int(float(sys.argv[1])); rng = np.random.default_rng(7)
isp = np.ones(N + 1, bool); isp[:2] = False; isp[4::2] = False
for i in range(3, int(N**0.5) + 1, 2):
    if isp[i]: isp[i*i::2*i] = False
P = np.nonzero(isp)[0].astype(np.int64)
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:2000000]])
Y = 100; small = P[P <= Y]; G = np.prod(1 - 1 / small.astype(float))   # Granville: survive the sieve to 100, density 1/(G log m)
SMALL = (3, 5, 7, 11, 13)
z = int(round(N ** (1/3))); stats = {k: [] for k in ("real", "coin", "cramer", "granville")}
for p in P[(P > z) & (P <= int(N**0.5))]:
    qs = P[np.searchsorted(P, p): np.searchsorted(P, N // p, side="right")]; m = p * qs - 2; L = np.log(m)
    c = np.full(len(qs), 2 * C2 * (p - 1) / (p - 2))
    for l in SMALL: c = c / (l * (l - 2) / (l - 1)**2) * np.where(m % l == 0, 0.0, l / (l - 1))
    d = np.clip(c / L, 0, 1)
    rough = np.ones(len(m), bool)
    for l in small: rough &= (m % l != 0)
    dg = np.where(rough, np.clip(1 / (G * L), 0, 1), 0.0)
    for k, hit, e in (("real", isp[m], d), ("coin", rng.random(len(m)) < d, d),
                      ("cramer", rng.random(len(m)) < 1 / L, 1 / L), ("granville", rng.random(len(m)) < dg, dg)):
        stats[k].append((len(qs), hit.sum() - e.sum(), e.sum()))
print(f"N = {N:.0e}, rows {len(stats['real'])}")
for k, v in stats.items():
    a = np.array(v, float); ratio = (a[:, 1]**2).sum() / a[:, 2].sum()
    by = []
    for lo, hi in ((0, 300), (300, 1000), (1000, 3000), (3000, 10**9)):
        s = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if s.sum() > 5: by.append(f"len {lo}-{hi}: {(a[s,1]**2).sum()/a[s,2].sum():.2f} ({s.sum()} rows)")
    print(f"  {k:10s} variance/mean {ratio:.3f}   " + "; ".join(by))
