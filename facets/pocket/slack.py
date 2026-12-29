# Slack inside the Weil bound for curves built from the middle and its edges. (Jason Viera Sr., 29 Dec 2026)
import numpy as np
P = 60000
isp = np.ones(P + 3, bool); isp[:2] = False
for i in range(2, int((P + 3)**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
ps = np.nonzero(isp[5:P])[0] + 5
def ap(p, f):
    x = np.arange(p, dtype=np.int64); v = f(x, p) % p
    sq = np.bincount((x * x) % p, minlength=p)                 # number of y with y^2 = v
    return p - sq[v].sum()                                     # a_p = p - #affine points
curves = {"y^2 = x^2 - 1 (conic)": lambda x, p: x * x - 1,
          "y^2 = (x-1) x (x+1)": lambda x, p: (x * x % p) * x - x,
          "control y^2 = x^3 + x + 1": lambda x, p: (x * x % p) * x + x + 1}
twin = isp[ps + 2] | isp[ps - 2]
for name, f in curves.items():
    a = np.array([ap(int(p), f) for p in ps]); s = a / (2 * np.sqrt(ps))
    print(f"{name}: primes 5..{P} ({len(ps)})")
    if np.all(a == a[0]):
        print(f"   a_p is always {a[0]} -> exactly p - 1 points every time: NO slack, nothing to grab"); continue
    zero = np.mean(a == 0)
    print(f"   slack s_p: mean {s.mean():+.4f}, mean |s| {np.abs(s).mean():.4f}, share exactly 0 (dead centre): {zero*100:.1f}%, max |s| {np.abs(s).max():.4f} (Weil bound = 1)")
    for lbl, msk in (("twin primes", twin), ("other primes", ~twin)):
        for r4 in (1, 3):
            mm = msk & (ps % 4 == r4)
            print(f"   {lbl:12s} p = {r4} mod 4 ({mm.sum():5d}): mean s {s[mm].mean():+.4f}  mean |s| {np.abs(s[mm]).mean():.4f}  mean s^2 {np.mean(s[mm]**2):.4f}")
    np.save(f"experiments/slack_{'conic' if 'conic' in name else ('edges' if 'x-1' in name else 'control')}.npy", np.c_[ps, a])
