import sys, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; rng = np.random.default_rng(9); rows = []; rs = np.random.default_rng(1)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1; x = design.designed_positions(n, w, rng)
    G = zside.gram([(x, T)], w); S = {1: white(G), 2: white(G**2)}; Q = Qline(Z0, x, w, T)
    idx = np.argsort(abs(Z0 - T))[:4]; gs = Z0[idx]
    def room(ds, k, m):
        Qq = Q.copy()
        for gg, dd in zip(gs[:m], ds):
            if dd > 1e-6: Qq = Qq + Qplant(gg, dd, x, w, T)
        return la.eigvalsh(S[k].T @ (Qq**k) @ S[k])[0]
    row = dict(T=float(T))
    for m in [1, 2, 3, 4]:
        for k in [1, 2]:
            def hides(D):                                   # can some pattern with one zero at D stay unheard?
                best = -np.inf
                for j in range(m):
                    free = [i for i in range(m) if i != j]
                    def f(z):
                        ds = np.zeros(m); ds[j] = D; ds[free] = z; return -room(ds, k, m)
                    if not free:
                        best = max(best, -f(np.zeros(0)))
                    else:
                        for st in range(3):
                            z0 = rs.uniform(0, 0.45, len(free)) if st else np.zeros(len(free))
                            r = minimize(f, z0, method='L-BFGS-B', bounds=[(0, 0.45)]*len(free), options=dict(maxiter=60))
                            best = max(best, -r.fun)
                    if best >= 0: return True
                return False
            lo, hi = 0.0, 0.45
            if hides(hi): Dw = 0.45
            else:
                for _ in range(10):
                    mid = (lo + hi)/2
                    if hides(mid): lo = mid
                    else: hi = mid
                Dw = hi
            row[f'm{m}k{k}'] = float(Dw)
    rows.append(row)
    print(f"T {T:6.0f}: worst hidden offset  k=1: " + ' '.join(f"{m} zeros {row[f'm{m}k1']:.3f}" for m in [1,2,3,4]) +
          " | k=2: " + ' '.join(f"{m} zeros {row[f'm{m}k2']:.3f}" for m in [1,2,3,4]), flush=True)
json.dump(rows, open('worst.json', 'w'), indent=1)
for k in [1, 2]:
    print(f'k={k}: ' + ' | '.join(f"{m} zeros: median {np.median([r[f'm{m}k{k}'] for r in rows]):.3f}, worst {max(r[f'm{m}k{k}'] for r in rows):.3f}" for m in [1,2,3,4]))
