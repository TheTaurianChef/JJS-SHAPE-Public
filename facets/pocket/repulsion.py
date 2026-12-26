"""The repulsion switching on (Jason Viera Sr.): let the primes into the Weil form one at a time and watch the gaps between zeros.
For each window l^2 the ground state's transform F is evaluated in ball arithmetic (python-flint); its real zeros up to H are found
by a fine sign scan + bisection. Gaps are unfolded by the local mean over 21 gaps, split below/above the run's reach
(reach = top of the unbroken run of zeta zeros matched to < 1/10 gap)."""
import numpy as np, json, sys, math, os
from flint import arb, ctx
Z = np.load('data/zeros1500.npy')
H = float(os.environ.get('H', 400)); STEP = float(os.environ.get('STEP', 0.02))
def vecfile(l2):
    for f in (f'facets/aclg/hp_vec_{l2}.txt',):
        if os.path.exists(f): return f
    import glob; return sorted(glob.glob(f'facets/aclg/hp_vec_{l2}_N*.txt'))[0]
def unfold(r):
    g = np.diff(r); k = 10; s = []
    for i in range(len(g)):
        lo, hi = max(0, i-k), min(len(g), i+k+1); s.append(g[i]/g[lo:hi].mean())
    return np.array(s)
def stats(s):
    if len(s) < 5: return None
    return dict(n=len(s), below025=float((s < .25).mean()), below05=float((s < .5).mean()), var=float(s.var()),
                hist=np.histogram(s, bins=np.linspace(0, 3, 16))[0].tolist())
def run(l2, bits, suf=''):
    ctx.prec = bits
    v = [arb(x) for x in open(f'facets/aclg/hp_vec_{l2}_N98{suf}.txt' if suf else vecfile(l2)).read().split()]
    N = len(v)-1; L = arb(l2).log() if isinstance(l2, int) else arb(str(l2)).log(); r2 = arb(2).sqrt()
    terms = [(v[0], arb(0))] + [(((-1)**j)*v[j]/r2, 2*arb.pi()*j/L) for j in range(1, N+1)]
    Lh = L/2
    def F(x):
        z = arb(repr(float(x))) if not isinstance(x, arb) else x; tot = arb(0)
        for c, om in terms:
            for o in ((om, -om) if j_nonzero(om) else (om,)):
                d = z-o
                tot += c*(L if abs(float(d.mid())) < 1e-30 else 2*(d*Lh).sin()/d)
        return tot
    def j_nonzero(om): return float(om.mid()) != 0.0
    def sgn(a):
        m = float(a.mid()); return 0 if m == 0 else (1 if m > 0 else -1)
    t = np.arange(0.5, H, STEP); f = [sgn(F(x)) for x in t]
    roots = []
    for i in range(len(t)-1):
        if f[i] != f[i+1] and f[i] != 0:
            a, b, fa = t[i], t[i+1], f[i]
            for _ in range(32):
                c = (a+b)/2; fc = sgn(F(c))
                if fc == fa: a = c
                else: b = c
            roots.append((a+b)/2)
    roots = np.array(roots)
    reach = 0.0
    for k, g in enumerate(Z[Z < H-1]):
        gap = (Z[k+1]-Z[k-1])/2 if k > 0 else Z[1]-Z[0]
        if len(roots) and np.min(np.abs(roots-g)) < 0.1*gap: reach = float(g)
        else: break
    s_all = unfold(roots) if len(roots) > 3 else np.array([])
    mid = (roots[:-1]+roots[1:])/2 if len(roots) > 1 else np.array([])
    below, above = s_all[mid < reach], s_all[mid > reach]
    # skip the first 10 gaps above the reach (transition) for the "own" statistics
    above_own = s_all[mid > reach+5] if reach > 0 else s_all
    return dict(l2=l2, N=N, bits=bits, primes=[p for p in range(2, int(l2)+1) if all(p % q for q in range(2, int(p**.5)+1))],
                reach=reach, nroots=int(len(roots)), nzeta=int((Z < H).sum()), roots=roots.tolist(),
                below=stats(below), above=stats(above_own), all=stats(s_all))
if __name__ == '__main__':
    out = {}
    for a in sys.argv[1:]:
        parts = a.split(':'); l2 = float(parts[0]); l2 = int(l2) if l2 == int(l2) else l2
        suf = parts[2] if len(parts) > 2 else ''
        r = run(l2, int(parts[1]), suf); r['keep'] = suf; out[str(l2)+suf] = r
        print(l2, suf, 'reach', round(r['reach'], 1), 'roots', r['nroots'], 'zeta', r['nzeta'],
              'below', r['below'] and {k: round(r['below'][k], 3) for k in ('n', 'below025', 'below05', 'var')},
              'above', r['above'] and {k: round(r['above'][k], 3) for k in ('n', 'below025', 'below05', 'var')}, flush=True)
        json.dump(out, open(f'experiments/repulsion_{"_".join(sys.argv[1:]).replace(":", "-")}.json', 'w'))
