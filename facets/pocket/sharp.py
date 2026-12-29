# Sharper row formula: sum over the actual primes q. Does the rows' lean survive? (Jason Viera Sr., 29 Dec 2026)
import numpy as np, sys
N = int(float(sys.argv[1])); z = int(round(N ** (1/3)))
isp = np.ones(N + 1, bool); isp[:2] = False
for i in range(2, int(N**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
P = np.nonzero(isp)[0]
C2 = np.prod([(p*(p-2))/((p-1)**2) for p in P[1:2000000]])
t = np.arange(2, N + 1, dtype=float)
out = []
for p in P[(P > z) & (P <= int(N**0.5))]:
    qs = P[(P >= p) & (P <= N // p)]; m = p * qs - 2
    act = isp[m].sum(); c = 2 * C2 * (p - 1) / (p - 2)
    T_ = t[p - 2: N // p - 1]; old = c * np.sum(1 / (np.log(T_) * np.log(p * T_)))
    new = c * np.sum(1 / np.log(m))
    out.append((p, act, old, new))
o = np.array(out, float); act, old, new = o[:, 1], o[:, 2], o[:, 3]
for name, e in (("old (integral)", old), ("new (actual q)", new)):
    T = act.sum() - e.sum(); coin = np.sqrt(((act - e)**2).sum())
    print(f"N={N:.0e} {name:15s} predicted {e.sum():9.0f}  actual {int(act.sum())}  miss {T:+7.0f} ({T/e.sum()*100:+.2f}%)  "
          f"coin-flip size {coin:5.0f}  lean = {abs(T)/coin:.2f}x")
r = act - new; R = len(r)
print(f"  with the sharp formula: squared bound sqrt(R*sum r^2) = {np.sqrt(R*(r**2).sum()):.0f}, sum|rows| = {np.abs(r).sum():.0f}, truth |T| = {abs(r.sum()):.0f}")
