# (1) Guess each row's sign from p's remainder. (2) The way up: the run as p climbs and as N grows. (Jason Viera Sr., 29 Dec 2026)
import numpy as np
NMAX = 10**8
isp = np.ones(NMAX + 1, bool); isp[:2] = False
for i in range(2, int(NMAX**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
P = np.nonzero(isp)[0]
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:2000000]])
def rows(N):
    z = int(round(N ** (1/3))); o = []
    for p in P[(P > z) & (P <= int(N**0.5))]:
        qs = P[(P >= p) & (P <= N // p)]; m = p * qs - 2
        o.append((p, isp[m].sum(), 2 * C2 * (p - 1) / (p - 2) * np.sum(1 / np.log(m))))
    return np.array(o, float)
o = rows(NMAX); p, act, ex = o[:, 0].astype(int), o[:, 1], o[:, 2]; r = act - ex; R = len(r)
print(f"N = 1e8: {R} rows, total miss {r.sum():+.1f}, coin-flip size {np.sqrt((r**2).sum()):.0f}")
print("(1) SIGN GUESS BY REMAINDER")
for m in (3, 4, 5, 8, 12, 24, 30):
    cls = p % m; chi = 0; df = 0; guess = np.zeros(R)
    for c in np.unique(cls):
        s = cls == c; chi += r[s].sum()**2 / (r[s]**2).sum(); df += 1; guess[s] = np.sign(r[s].sum())
    acc = (np.sign(r) == guess).mean()
    # honest version: guess each row from the OTHER rows of its class (leave-one-out)
    loo = np.array([np.sign(r[(cls == cls[i])].sum() - r[i]) for i in range(R)]); acc2 = (np.sign(r) == loo).mean()
    print(f"  mod {m:2d}: {df} classes, chi2 {chi:6.1f} (chance ~{df}), guess right {acc*100:.1f}% (fair, leave-one-out {acc2*100:.1f}%)")
print("(2a) THE WAY UP, ROWS: running sum of misses as p climbs, in coin-flip units")
cs = np.cumsum(r); sd = np.sqrt(np.cumsum(r**2)); w = cs / sd
for i in np.linspace(0, R - 1, 12).astype(int): print(f"  p <= {p[i]:5d}: running {cs[i]:+7.1f}  = {w[i]:+.2f} units")
print(f"  sign changes of the running sum: {(np.diff(np.sign(cs)) != 0).sum()};  max |units| {np.abs(w).max():.2f}")
print("(2b) THE WAY UP, SIZE: total miss at each N")
Ns = [int(x) for x in np.round(np.logspace(6, 8, 21))]
res = []
for N in Ns:
    o2 = rows(N); rr = o2[:, 1] - o2[:, 2]; res.append((N, rr.sum(), np.sqrt((rr**2).sum()), o2[:, 1].sum()))
    print(f"  N {N:>10d}: miss {rr.sum():+8.1f}  coin {np.sqrt((rr**2).sum()):6.1f}  units {rr.sum()/np.sqrt((rr**2).sum()):+.2f}  rel {rr.sum()/o2[:,1].sum()*100:+.3f}%", flush=True)
np.save("experiments/signs_way.npy", np.array(res)); np.save("experiments/signs_rows.npy", np.c_[p, r, w])
