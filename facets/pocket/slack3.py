# y cubed: slack of cube curves built from the middle and its edges. (Jason Viera Sr., 29 Dec 2026)
import numpy as np
P = 60000
isp = np.ones(P + 3, bool); isp[:2] = False
for i in range(2, int((P + 3)**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
ps = np.nonzero(isp[5:P])[0] + 5
def ap(p, f):
    x = np.arange(p, dtype=np.int64); v = f(x, p) % p
    cub = np.bincount((x * x % p) * x % p, minlength=p)      # number of y with y^3 = v
    return p - cub[v].sum()
lower = isp[ps + 2]; upper = isp[ps - 2]
for name, f in (("y^3 = x^2 - 1", lambda x, p: x * x - 1), ("y^3 = (x-1) x (x+1)", lambda x, p: (x * x % p) * x - x)):
    a = np.array([ap(int(p), f) for p in ps]); s = a / (2 * np.sqrt(ps))
    print(f"{name}: {len(ps)} primes; max |s| {np.abs(s).max():.3f}; dead centre (s = 0): {np.mean(a == 0)*100:.1f}%")
    for r in (1, 2):
        m = ps % 3 == r; print(f"   p = {r} mod 3 ({m.sum()}): dead centre {np.mean(a[m] == 0)*100:.1f}%, mean s^2 {np.mean(s[m]**2):.3f}")
    for lbl, m in (("lower twins (p+2 prime)", lower), ("upper twins (p-2 prime)", upper), ("not in a twin pair", ~lower & ~upper)):
        q = m & (ps % 3 == 1)
        print(f"   {lbl:24s} n={m.sum():5d}: share with p = 2 mod 3 {np.mean(ps[m] % 3 == 2)*100:5.1f}%;  among p = 1 mod 3: mean s {s[q].mean() if q.any() else float('nan'):+.3f}, mean s^2 {np.mean(s[q]**2) if q.any() else float('nan'):.3f}")
