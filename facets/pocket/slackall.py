# y^l for all primes l: y^l = (x-1)x(x+1). (Jason Viera Sr., 29 Dec 2026)
import numpy as np
P = 30000
isp = np.ones(P + 3, bool); isp[:2] = False
for i in range(2, int((P + 3)**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
ps = np.nonzero(isp[17:P])[0] + 17; lower = isp[ps + 2]
for l in (2, 3, 5, 7, 11, 13):
    a = []
    for p in ps:
        x = np.arange(p, dtype=np.int64); v = ((x * x % p) * x - x) % p
        pw = np.ones(p, np.int64)
        for _ in range(l): pw = pw * x % p
        a.append(p - np.bincount(pw, minlength=p)[v].sum())
    a = np.array(a); s = a / np.sqrt(ps); one = ps % l == 1
    tw, ot = one & lower, one & ~lower
    print(f"l = {l:2d}: dead centre {np.mean(a == 0)*100:5.1f}% (all p != 1 mod l: {bool(np.all(a[~one] == 0))}); "
          f"lower twins at the centre {np.mean(a[lower] == 0)*100:5.1f}%; among p = 1 mod l: twins mean s^2 {np.mean(s[tw]**2):.3f} "
          f"(n={tw.sum()}) vs others {np.mean(s[ot]**2):.3f} (n={ot.sum()}); mean s twins {s[tw].mean():+.3f} others {s[ot].mean():+.3f}", flush=True)
