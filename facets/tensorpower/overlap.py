import sys, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; rng = np.random.default_rng(21); rs = np.random.default_rng(2); rows = []
for T in np.arange(300, 1601, 100.0):
    fac = []
    for c in (T - 0.5, T, T + 0.5):
        n = int(round(design.count_in_window(c, w))) + 1; x = design.designed_positions(n, w, rng)
        G = zside.gram([(x, c)], w); fac.append((x, c, {1: white(G), 2: white(G**2)}, Qline(Z0, x, w, c)))
    gs = Z0[np.argsort(abs(Z0 - T))[:4]]
    def room(ds, k, m, which):
        out = []
        for (x, c, S, Q) in which:
            Qq = Q.copy()
            for gg, dd in zip(gs[:m], ds):
                if dd > 1e-6: Qq = Qq + Qplant(gg, dd, x, w, c)
            out.append(la.eigvalsh(S[k].T @ (Qq**k) @ S[k])[0])
        return min(out)
    row = dict(T=float(T))
    for label, which in [('one', [fac[1]]), ('three', fac)]:
        for m in [2, 4]:
            for k in [1, 2]:
                def hides(D):
                    for j in range(m):
                        free = [i for i in range(m) if i != j]
                        def f(z):
                            ds = np.zeros(m); ds[j] = D; ds[free] = z; return -room(ds, k, m, which)
                        for st in range(3):
                            z0 = rs.uniform(0, 0.45, len(free)) if st else np.zeros(len(free))
                            r = minimize(f, z0, method='L-BFGS-B', bounds=[(0, 0.45)]*len(free), options=dict(maxiter=60))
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
                row[f'{label}_m{m}k{k}'] = float(Dw)
    rows.append(row)
    print(f"T {T:6.0f}: " + ' | '.join(f"{lab} facet{'s' if lab=='three' else ''}, {m} zeros: k1 {row[f'{lab}_m{m}k1']:.3f} k2 {row[f'{lab}_m{m}k2']:.3f}" for lab in ['one','three'] for m in [2,4]), flush=True)
    json.dump(rows, open('overlap.json', 'w'), indent=1)
for lab in ['one', 'three']:
    for m in [2, 4]:
        print(f'{lab:5s} {m} zeros: ' + ' | '.join(f"k={k} median {np.median([r[f'{lab}_m{m}k{k}'] for r in rows]):.3f}, worst {max(r[f'{lab}_m{m}k{k}'] for r in rows):.3f}" for k in [1, 2]))
