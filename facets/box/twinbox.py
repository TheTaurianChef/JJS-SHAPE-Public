import numpy as np, math, json
N = 1_010_000
sv = np.ones(N + 1, bool); sv[:2] = False
for i in range(2, int(N**.5) + 1):
    if sv[i]: sv[i*i::i] = False
def pairs(c, k=4):
    out = []; d = 1
    while len(out) < k and d < c - 1:
        if sv[c - d] and sv[c + d]: out.append((c - d, c + d))
        d += 1
    return out
TT = 2*math.pi
t = np.linspace(1e-4, TT, 6000)
a, b, n = -3.0, 3.0, 6000
Z = np.concatenate([a + 1e-4j + (b - a)*np.linspace(0, 1, n), b + 1j*(1e-4 + (TT - 1e-4)*np.linspace(0, 1, n)),
                    b + 1j*TT - (b - a)*np.linspace(0, 1, n), a + 1j*(TT - (TT - 1e-4)*np.linspace(0, 1, n))])
rows = []
for c in range(6, 1_000_000, 6):
    if not (sv[c - 1] and sv[c + 1]): continue
    P = pairs(c)
    if len(P) < 4: continue
    lam = np.array([math.log(q/p)*c/2 for p, q in P])       # ~ offsets d
    f = lambda z: 4*(np.cosh(z*lam[0])*np.cosh(z*lam[3]) - np.cosh(z*lam[1])*np.cosh(z*lam[2]))
    v = f(1j*t).real; on = int(np.sum(np.sign(v[:-1]) != np.sign(v[1:])))
    A = min(3.0, 300.0/(lam[0] + lam[3] + lam[1] + lam[2])); Zs = Z.real*A/3.0 + 1j*Z.imag
    ph = np.unwrap(np.angle(f(Zs))); tot = round((ph[-1] - ph[0])/(2*math.pi))
    rows.append((c, [q - c for p, q in P], on, tot))
c = np.array([r[0] for r in rows]); on = np.array([r[2] for r in rows]); tot = np.array([r[3] for r in rows])
allon = on == tot
print(f"twin centres with a 2x2 box: {len(rows)}; boxes with EVERY zero on the line: {allon.sum()} ({100*allon.mean():.1f}%)")
for lo, hi in ((0, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6)):
    k = (c >= lo) & (c < hi); print(f"   centres {int(lo):>7d}-{int(hi):>7d}: {k.sum():5d} boxes, all-on-line {100*allon[k].mean():5.1f}%, share of zeros on line {100*on[k].sum()/tot[k].sum():.1f}%")
last_off = c[~allon].max() if (~allon).any() else None
print("largest twin centre whose box has a zero OFF the line:", last_off)
from collections import Counter
pat = Counter(tuple(r[1]) for r in rows); bad = Counter(tuple(r[1]) for r in rows if r[2] != r[3])
print("most common offset patterns (d1..d4): all-on vs some-off:")
for p_, k_ in pat.most_common(8): print(f"   {p_}: {k_} boxes, {bad.get(p_, 0)} with a zero off the line")
json.dump(dict(rows=rows), open('twinbox.json', 'w'))
