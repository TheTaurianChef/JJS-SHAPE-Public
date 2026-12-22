import sys, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import pside, design, zside
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
orig = pside.primepowers
def eta2(x, w, T):
    Q, G = pside.build(x, w, T)
    pside.primepowers = lambda M: (np.zeros(0), np.zeros(0)); P, _ = pside.build(x, w, T); pside.primepowers = orig
    Pi = P - Q; S2 = white(G**2)
    return float(la.eigvalsh(S2.T @ (Q**2) @ S2)[0]/la.norm(S2.T @ (2*Q*Pi) @ S2, 2))
w = 1.0; rng = np.random.default_rng(77); rs = np.random.default_rng(3); rows = []
for T in np.arange(300, 1601, 100.0):
    chosen = []
    for c in (T - 0.5, T, T + 0.5):
        n = int(round(design.count_in_window(c, w))) + 1
        cands = [design.designed_positions(n, w, rng) for _ in range(4)]
        es = [eta2(x, w, c) for x in cands]; b = int(np.argmax(es)); chosen.append((cands[b], c, es[b], es))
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
    rows.append(dict(T=float(T), tol=tol, members=[e for _, _, e, _ in chosen], cands=[es for _, _, _, es in chosen], hide4=Dw))
    print(f'T {T:6.0f}: picked members tolerate {", ".join(f"{100*e:.0f}%" for _, _, e, _ in chosen)} -> trio {100*tol:.1f}% '
          f'(candidates ranged {100*min(min(es) for *_, es in chosen):.0f}-{100*max(max(es) for *_, es in chosen):.0f}%) | 4 zeros hide up to {Dw:.3f}', flush=True)
    json.dump(rows, open('pick.json', 'w'), indent=1)
t = np.array([r['tol'] for r in rows]); h = np.array([r['hide4'] for r in rows])
print(f'picked squared trio: tolerance median {100*np.median(t):.1f}%, weakest {100*t.min():.1f}% | 4-zero hiding median {np.median(h):.3f}, worst {h.max():.3f}')
