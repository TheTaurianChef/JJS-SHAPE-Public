"""How high does the Weil-form ground state (ACLG window, primes <= l^2) track zeta's zeros? Evaluated in high precision
(double precision drowns in cancellation). Jason: Keating vs Connes on one chart."""
import numpy as np, json, math, mpmath as mp, sys
Z = np.load('data/zeros1500.npy')
mp.mp.dps = int(__import__("os").environ.get("DPS", "80"))
H = float(sys.argv[1]) if len(sys.argv) > 1 else 120
out = {}
REF = {}
for l2 in [int(a) for a in sys.argv[2:]] or (13, 29, 53, 97):
    v = [mp.mpf(s) for s in open(f'facets/aclg/hp_vec_{l2}{__import__("os").environ.get("SUF","")}.txt').read().split()]
    N = len(v)-1; L = mp.log(l2); r2 = mp.sqrt(2)
    coef = [(v[0], mp.mpf(0))]+[((-1)**j*v[j]/r2, 2*mp.pi*j/L) for j in range(1, N+1)]
    def F(z):
        z = mp.mpf(z); tot = mp.mpf(0)
        for c, om in coef:
            for o in ((om, -om) if om else (om,)):
                d = z-o; tot += c*(L if d == 0 else 2*mp.sin(d*L/2)/d)
        return tot
    t = np.arange(1, H, 0.05); f = [F(x) for x in t]
    roots = []
    for i in range(len(t)-1):
        if mp.sign(f[i]) != mp.sign(f[i+1]):
            a, b, fa, fb = mp.mpf(t[i]), mp.mpf(t[i+1]), f[i], f[i+1]
            for _ in range(40):  # Illinois regula falsi
                c = (a*fb-b*fa)/(fb-fa); fc = F(c)
                if mp.sign(fc) == mp.sign(fb): b, fb = c, fc; fa /= 2
                else: a, fa, b, fb = b, fb, c, fc
                if abs(b-a) < mp.mpf(10)**-30: break
            roots.append(c)
    zz = np.array([float(r) for r in roots])
    rows = []; reach = 0.0; broken = False
    for k, g in enumerate(Z[Z < H-1]):
        gap = (Z[k+1]-Z[k-1])/2 if k > 0 else Z[1]-Z[0]
        e = float(min(abs(r-mp.mpf(g)) for r in roots)) if roots else 1e9
        ok = e < 0.1*gap
        if ok and not broken: reach = float(g)
        if not ok: broken = True
        rows.append((float(g), e, bool(ok)))
    digs = {}
    for k in (1, 5, 10, 20, 40, 80, 160):
        if k <= len(rows):
            g = REF.get(k) or REF.setdefault(k, mp.zetazero(k).imag)
            digs[k] = float(-mp.log10(min(abs(r-g) for r in roots)+mp.mpf(10)**-79))
    out[l2] = dict(digits=digs, primes=sum(all(p % q for q in range(2, int(p**.5)+1)) for p in range(2, l2+1)), reach=reach,
                   matched=int(sum(r[2] for r in rows)), zeta_zeros=len(rows), transform_zeros=len(roots),
                   rows=rows)
    print(l2, {k: out[l2][k] for k in ('primes', 'reach', 'matched', 'zeta_zeros', 'transform_zeros')},
          'digits:', {k: round(x, 1) for k, x in digs.items()}, flush=True)
json.dump(out, open(f'experiments/formreach_{"_".join(map(str,out))}.json', 'w'), indent=1)
