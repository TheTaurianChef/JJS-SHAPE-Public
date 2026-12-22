import sys, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
from scipy.special import loggamma
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import design, zside
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
Ns = lambda x: (np.imag(loggamma(0.25 + 0.5j*x)) - 0.5*x*np.log(np.pi))/np.pi + 1
tg = np.linspace(5, 2100, 2000001); fence = np.interp(np.arange(1, 1501) - 0.5, Ns(tg), tg)
old = json.load(open('pick.json'))
w = 1.0; rng = np.random.default_rng(77); rs = np.random.default_rng(3); rows = []
def dfence(x, c):
    G = zside.gram([(x, c)], w); S = white(G**2); Q = Qline(fence, x, w, c); g = fence[np.argmin(abs(fence - c))]
    r = lambda d: la.eigvalsh(S.T @ ((Q + Qplant(g, d, x, w, c))**2) @ S)[0]
    if r(0.45) >= 0: return 0.45
    lo, hi = 1e-4, 0.45
    for _ in range(20):
        m = (lo + hi)/2
        if r(m) < 0: hi = m
        else: lo = m
    return hi
for ti, T in enumerate(np.arange(300, 1601, 100.0)):
    chosen = []
    for mi, c in enumerate((T - 0.5, T, T + 0.5)):
        n = int(round(design.count_in_window(c, w))) + 1
        cands = [design.designed_positions(n, w, rng) for _ in range(4)]
        es = old[ti]['cands'][mi]; df = [dfence(x, c) for x in cands]
        score = [e/d**2 for e, d in zip(es, df)]; b = int(np.argmax(score)); chosen.append((cands[b], c, es[b], df[b]))
    tol = min(e for _, _, e, _ in chosen)
    fac = []
    for x, c, _, _ in chosen:
        G = zside.gram([(x, c)], w); fac.append((x, c, white(G**2), Qline(Z0, x, w, c)))
    gs = Z0[np.argsort(abs(Z0 - T))[:4]]
    def room(ds):
        out = []
        for (x, c, S, Q) in fac:
            Qq = Q.copy()
            for gg, dd in zip(gs, ds):
                if dd > 1e-6: Qq = Qq + Qplant(gg, dd, x, w, c)
            out.append(la.eigvalsh(S.T @ (Qq**2) @ S)[0])
        return min(out)
    def hides(D):
        for j in range(4):
            free = [i for i in range(4) if i != j]
            def f(z):
                ds = np.zeros(4); ds[j] = D; ds[free] = z; return -room(ds)
            for st in range(3):
                z0 = rs.uniform(0, 0.45, 3) if st else np.zeros(3)
                r = minimize(f, z0, method='L-BFGS-B', bounds=[(0, 0.45)]*3, options=dict(maxiter=60))
                if -r.fun >= 0: return True
        return False
    if hides(0.45): Dw = 0.45
    else:
        lo, hi = 0.0, 0.45
        for _ in range(9):
            mid = (lo + hi)/2
            if hides(mid): lo = mid
            else: hi = mid
        Dw = hi
    rows.append(dict(T=float(T), tol=tol, dfence=[d for *_, d in chosen], hide4=Dw, old_tol=old[ti]['tol'], old_hide4=old[ti]['hide4']))
    print(f'T {T:6.0f}: trio tolerance {100*tol:5.1f}% (tolerance-only pick {100*old[ti]["tol"]:5.1f}%) | 4 zeros hide up to {Dw:.3f} (was {old[ti]["hide4"]:.3f})', flush=True)
    json.dump(rows, open('pick2.json', 'w'), indent=1)
t = np.array([r['tol'] for r in rows]); h = np.array([r['hide4'] for r in rows])
print(f'picked for both: tolerance median {100*np.median(t):.1f}%, weakest {100*t.min():.1f}% | 4-zero hiding median {np.median(h):.3f}, worst {h.max():.3f} | tolerance/hiding^2 {np.median(t)/np.median(h)**2*100:.0f}')
