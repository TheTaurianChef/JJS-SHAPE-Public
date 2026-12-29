# Check the 2-sigma hints at l = 11, 13 with more primes (only p = 1 mod l matter; others are dead centre).
import numpy as np
P = 400000
isp = np.ones(P + 3, bool); isp[:2] = False
for i in range(2, int((P + 3)**0.5) + 1):
    if isp[i]: isp[i*i::i] = False
for l in (11, 13):
    ps = np.nonzero(isp[17:P])[0] + 17; ps = ps[ps % l == 1]; lower = isp[ps + 2]; a = []
    for p in ps:
        x = np.arange(p, dtype=np.int64); v = ((x * x % p) * x - x) % p; pw = np.ones(p, np.int64)
        for _ in range(l): pw = pw * x % p
        a.append(p - np.bincount(pw, minlength=p)[v].sum())
    s = np.array(a) / np.sqrt(ps); t, o = s[lower], s[~lower]
    se2 = np.sqrt(np.var(t**2) / len(t) + np.var(o**2) / len(o)); se1 = np.sqrt(np.var(t) / len(t) + np.var(o) / len(o))
    print(f"l = {l}: p = 1 mod l up to {P}: twins n={len(t)}, others n={len(o)}; mean s^2 {np.mean(t**2):.2f} vs {np.mean(o**2):.2f} "
          f"({(np.mean(t**2)-np.mean(o**2))/se2:+.1f} sigma); mean s {t.mean():+.3f} vs {o.mean():+.3f} ({(t.mean()-o.mean())/se1:+.1f} sigma)", flush=True)
