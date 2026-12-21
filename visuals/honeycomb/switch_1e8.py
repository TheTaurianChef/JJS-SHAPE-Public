# Does the honeycomb angle of a 6k+1 prime predict whether the next prime switches side of six?
import numpy as np, json, math
X = 100_000_000
sv = np.ones(X+1, bool); sv[:2] = False
for i in range(2, int(X**.5)+1):
    if sv[i]: sv[i*i::i] = False
P = np.nonzero(sv)[0]; P = P[P > 3]
nxt = dict(zip(P[:-1].tolist(), P[1:].tolist()))
def sqrt_mod(a, p):  # Tonelli-Shanks
    q, s = p-1, 0
    while q % 2 == 0: q //= 2; s += 1
    z = 2
    while pow(z, (p-1)//2, p) != p-1: z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q+1)//2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1: t2 = t2*t2 % p; i += 1
        b = pow(c, 1 << (m-i-1), p); m, c, t, r = i, b*b % p, t*b*b % p, r*b % p
    return r
def rep(p):  # p = c^2 + 3 d^2 (Cornacchia)
    x = sqrt_mod(p-3, p)
    if x <= p//2: x = p - x
    a, b, lim = p, x, math.isqrt(p)
    while b > lim: a, b = b, a % b
    d2 = (p - b*b) // 3; d = math.isqrt(d2)
    assert d*d == d2; return b, d
ang, sw, gp = [], [], []
for p in P[P % 6 == 1][:-1].tolist():
    if p not in nxt: continue
    c, d = rep(p)
    th = math.degrees(math.atan2(d*math.sqrt(3), c)) % 60.0   # fold by the six turns
    th = min(th, 60 - th)                                     # fold by the mirror -> [0, 30]
    q = nxt[p]; ang.append(th); sw.append(q % 6 != 1); gp.append(q - p)
ang, sw, gp = np.array(ang), np.array(sw), np.array(gp)
bins = np.linspace(0, 30, 7); k = np.clip(np.digitize(ang, bins)-1, 0, 5)
rate = np.array([sw[k == i].mean() for i in range(6)]); cnt = np.bincount(k, minlength=6)
print('6k+1 primes to 1e8:', len(sw), ' overall switch', f'{sw.mean():.2%}')
for i in range(6): print(f'  angle {bins[i]:4.0f}-{bins[i+1]:2.0f} deg: {cnt[i]:6d} primes, switch {rate[i]:.2%}, mean gap {gp[k==i].mean():.2f}')
spread = rate.max() - rate.min()
rng = np.random.default_rng(1); sh = []
for _ in range(1000):
    s2 = rng.permutation(sw); r2 = np.array([s2[k == i].mean() for i in range(6)]); sh.append(r2.max() - r2.min())
pv = np.mean(np.array(sh) >= spread)
print(f'spread of switch rate across angles {spread:.2%}; shuffled: median {np.median(sh):.2%}, 95% {np.quantile(sh, .95):.2%}; p-value {pv:.3f}')
cr = np.corrcoef(ang, gp)[0, 1]; print(f'correlation angle vs gap {cr:+.4f}')
json.dump(dict(bins=bins.tolist(), rate=rate.tolist(), cnt=cnt.tolist(), overall=float(sw.mean()), spread=float(spread),
               shuffle95=float(np.quantile(sh, .95)), p=float(pv), corr_gap=float(cr)), open('switch_1e8.json', 'w'))
