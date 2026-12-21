import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design, pside
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
def tol(Q, G, k):
    S = white(G**k); lam = la.eigvalsh(S.T @ (Q**k) @ S); m = np.abs(Q).max(); s2 = la.norm(S, 2)**2
    f = lambda eps: s2*la.norm((np.abs(Q) + eps*m)**k - np.abs(Q)**k) - lam[0]
    if lam[0] <= 0: return lam[0]/lam.mean(), 0.0
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi)/2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return lam[0]/lam.mean(), lo
w = 1.0; rows = []
rng = np.random.default_rng(9)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1; x = design.designed_positions(n, w, rng)
    Qp, Gp = pside.build(x, w, T); Qz = Qline(Z0, x, w, T); Gz = zside.gram([(x, T)], w)
    agree = float(np.abs(Qp - Qz).max()/np.abs(Qz).max())
    r1, e1 = tol(Qp, Gp, 1); r2, e2 = tol(Qp, Gp, 2)
    rows.append(dict(T=float(T), agree=agree, r1=r1, e1=e1, r2=r2, e2=e2, zone='zeros known'))
    print(f'T {T:6.0f} n={n}: primes vs zeros max entry diff {agree:.1e} | primes-only k=1 room {r1:.3f} tol {e1:.3f} | k=2 room {r2:.3f} tol {e2:.3f}', flush=True)
rng2 = np.random.default_rng(13)
for T in [2000., 2500., 3000., 3500., 4000.]:
    for rep in range(3):
        Tt = T + rng2.uniform(0, 50); n = int(round(design.count_in_window(Tt, w))) + 1; x = design.designed_positions(n, w, rng2)
        Qp, Gp = pside.build(x, w, Tt); r1, e1 = tol(Qp, Gp, 1); r2, e2 = tol(Qp, Gp, 2)
        rows.append(dict(T=float(Tt), agree=None, r1=r1, e1=e1, r2=r2, e2=e2, zone='primes only'))
        print(f'T {Tt:6.0f} n={n}: primes-only k=1 room {r1:.3f} tol {e1:.3f} | k=2 room {r2:.3f} tol {e2:.3f}', flush=True)
json.dump(rows, open('primes.json', 'w'), indent=1)
for zone in ['zeros known', 'primes only']:
    R = [r for r in rows if r['zone'] == zone]
    print(zone, f': median tolerance k=1 {np.median([r["e1"] for r in R]):.3f}, k=2 {np.median([r["e2"] for r in R]):.3f}; '
          f'weakest k=1 {min(r["e1"] for r in R):.3f}, k=2 {min(r["e2"] for r in R):.3f}; k=2 gain median {np.median([r["e2"]/max(r["e1"],1e-9) for r in R]):.2f}x')
