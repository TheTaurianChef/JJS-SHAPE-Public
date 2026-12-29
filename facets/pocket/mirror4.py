# Jason's mirror conjecture: four primes mirrored about a middle m (sum 4m). (Jason Viera Sr., 29 Dec 2026)
import numpy as np, numba, time
@numba.njit
def scan(isp, M, need):
    # for each m <= M: smallest 'need' values a >= 1 with m-a and m+a both prime; return the need-th a (0 if none)
    out = np.zeros(M + 1, np.int64)
    for m in range(3, M + 1):
        c = 0
        for a in range(1, m - 1):
            if isp[m - a] and isp[m + a]:
                c += 1
                if c == need: out[m] = a; break
    return out
@numba.njit
def twinb(isp, M):
    res = []
    for m in range(6, M, 6):
        if isp[m - 1] and isp[m + 1]:
            for b in range(2, m - 1):
                if isp[m - b] and isp[m + b]: res.append((m, b)); break
    return res
NMAX = 2 * 10**9 + 10; t0 = time.time()
isp = np.ones(NMAX, np.bool_); isp[:2] = False; isp[4::2] = False
for i in range(3, int(NMAX**0.5) + 1, 2):
    if isp[i]: isp[i*i::2*i] = False
print("sieve", round(time.time()-t0), "s", flush=True)
M = 10**7; b2 = scan(isp, M, 2)
fail = np.nonzero(b2[3:] == 0)[0] + 3
print(f"(J1) every m <= 1e7: middles with NO mirror quadruple: {len(fail)}; the largest such m: {fail.max() if len(fail) else None}")
print(f"     list: {fail.tolist()[:40]}")
big = np.argmax(b2); print(f"     largest outer arm b needed: {b2[big]} at m = {big}")
tb = np.array(twinb(isp, 10**9))
print(f"(J2) twin middles to 1e9: {len(tb)}, every one has a second mirror pair: {bool((tb[:,1] > 0).all())}")
m, b = tb[:, 0].astype(float), tb[:, 1]
print(f"     largest b needed: {b.max()} at m = {tb[np.argmax(b),0]};  mean b / log^2 m = {np.mean(b / np.log(m)**2):.3f}")
for lo in (1e3, 1e5, 1e7, 1e9 / 10):
    s = (m > lo) & (m <= lo * 10); print(f"     m in ({lo:.0e}, {lo*10:.0e}]: mean b {b[s].mean():.1f}, max b {b[s].max()}, log^2(m) ~ {np.log(lo*3)**2:.0f}")
