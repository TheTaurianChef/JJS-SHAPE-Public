# Why is the next prime after an upper twin more likely to stay on the same side of six?
import numpy as np, json, math
LO, HI = 50_000_000, 100_000_000
sv = np.ones(HI+300, bool); sv[:2] = False
for i in range(2, int((HI+300)**.5)+1):
    if sv[i]: sv[i*i::i] = False
def rates_real():
    p = np.nonzero(sv[LO:HI])[0] + LO; p = p[p % 6 == 1]
    nxt = np.array([0]); P = np.nonzero(sv[LO:HI+300])[0] + LO
    q = P[np.searchsorted(P, p, side='right')]; sw = q % 6 == 5; up = sv[p-2]
    return float(sw[up].mean()), float(sw[~up].mean()), int(up.sum())
r_up, r_ot, n_up = rates_real()
print(f'REAL ({LO:.0e}-{HI:.0e}): after upper twin {r_up:.2%} | after other 6k+1 {r_ot:.2%} | gap {r_ot-r_up:+.2%} ({n_up} upper twins)')
lnN = math.log((LO*HI)**.5)
H = [-2] + [h for h in range(0, 220) if (1+h) % 6 in (1, 5)]     # offsets from p = 6k+1: -2, 0, 4, 6, 10, 12, ...
H = np.array(H)
def model(z, n=12_000_000, seed=0, qs=None, batch=1_000_000):
    rng = np.random.default_rng(seed)
    if qs is None: qs = [q for q in range(5, z+1) if all(q % d for d in range(2, int(q**.5)+1))]
    dens = 1/lnN / (1/3 * np.prod([1-1/q for q in qs]))
    c = np.zeros(4)   # switches/count after upper twin, after other
    for _ in range(n//batch):
        p = rng.integers(LO//6, HI//6, batch)*6 + 1
        ok = np.ones((batch, len(H)), bool)
        for q in qs:
            pm = (p % q).astype(np.int16); ok &= ((pm[:, None] + (H % q).astype(np.int16)[None, :]) % q) != 0
        pr = ok & (rng.random((batch, len(H)), dtype=np.float32) < dens)
        after = pr[:, 2:]; h = H[2:][np.argmax(after, 1)]; sw = (h % 6) == 4; m = pr[:, 1] & after.any(1)
        u = m & pr[:, 0]; o = m & ~pr[:, 0]
        c += [sw[u].sum(), u.sum(), sw[o].sum(), o.sum()]
    return c[0]/c[1], c[2]/c[3], int(c[1])
out = dict(real=dict(up=r_up, other=r_ot, n=n_up), model={})
for z in [3, 5, 7, 11, 13, 17, 23, 31, 47, 97]:
    a, b, k = model(z)
    print(f'model z={z:3d}: after upper twin {a:.2%} | other {b:.2%} | gap {b-a:+.2%}  ({k} upper twins)')
    out['model'][z] = dict(up=a, other=b, n=k)
for q in [5, 7, 11, 13]:
    a, b, k = model(0, qs=[q], seed=q)
    print(f'only q={q:2d}: after upper twin {a:.2%} | other {b:.2%} | gap {b-a:+.2%}')
    out['single_%d' % q] = dict(up=float(a), other=float(b))
json.dump(out, open('why_twin.json', 'w'))
