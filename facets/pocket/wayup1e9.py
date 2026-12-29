# The way up, 10^8 -> 10^9. (Jason Viera Sr., 29 Dec 2026)
import numpy as np, time
NMAX = 10**9; t0 = time.time()
isp = np.ones(NMAX + 1, bool); isp[:2] = False; isp[4::2] = False
for i in range(3, int(NMAX**0.5) + 1, 2):
    if isp[i]: isp[i*i::2*i] = False
P = np.nonzero(isp)[0].astype(np.int64); print("sieve", round(time.time()-t0), "s", flush=True)
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:2000000]])
SMALL = (3, 5, 7, 11, 13)
def miss(N):
    z = int(round(N ** (1/3))); tot = 0.0; var = 0.0
    for p in P[(P > z) & (P <= int(N**0.5))]:
        lo = np.searchsorted(P, p); hi = np.searchsorted(P, N // p, side="right")
        qs = P[lo:hi]; m = p * qs - 2
        c = np.full(len(qs), 2 * C2 * (p - 1) / (p - 2))
        for l in SMALL: c = c / (l * (l - 2) / (l - 1)**2) * np.where(m % l == 0, 0.0, l / (l - 1))
        r = isp[m].sum() - np.sum(c / np.log(m)); tot += r; var += r * r
    return tot, np.sqrt(var)
Ns = np.unique(np.round(np.logspace(8, 9, 50)).astype(np.int64)); out = []
for N in Ns:
    t = time.time(); T, s = miss(int(N)); out.append((N, T, s)); np.save("experiments/wayup_1e9.npy", np.array(out))
    print(f"N {N:>11d}: miss {T:+9.1f}  coin {s:7.1f}  units {T/s:+.2f}  ({time.time()-t:.0f}s)", flush=True)
