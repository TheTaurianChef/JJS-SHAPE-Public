import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../snowflake'); import zside, design
src = open('../snowflake/hear.py').read().split("rng = np.random")[0]; exec(src)
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
def tolerance(Q, S, k):
    A = np.abs(Q); m = A.max(); lam = la.eigvalsh(S.T @ (Q**k) @ S)[0]; s2 = la.norm(S, 2)**2
    if lam <= 0: return 0.0
    f = lambda e: s2*la.norm((A + e*m)**k - A**k) - lam
    lo, hi = 0.0, 1.0
    if f(hi) < 0: return 1.0
    for _ in range(40):
        mid = (lo + hi)/2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return lo
def dcrit_k(Q, g, x, w, T, S, k, hi=0.45):
    r = lambda d: la.eigvalsh(S.T @ ((Q + Qplant(g, d, x, w, T))**k) @ S)[0]
    if r(hi) >= 0: return None
    lo = 1e-4
    for _ in range(24):
        m = (lo + hi)/2
        if r(m) < 0: hi = m
        else: lo = m
    return hi
w = 1.0; out = {}
L = {'zeta (q=1)': (1, zside.Z), 'q=3': (3, np.load('lz_3.npy')), 'q=5': (5, np.load('lz_5.npy')), 'q=15': (15, np.load('lz_15.npy'))}
for name, (q, Z) in L.items():
    NL = (lambda T: T/(2*np.pi)*np.log(T/(2*np.pi*np.e))) if q == 1 else (lambda T, q=q: T/(2*np.pi)*np.log(q*T/(2*np.pi*np.e)))
    rng = np.random.default_rng(7); res = {1: dict(E=[], D=[], C=[]), 2: dict(E=[], D=[], C=[])}
    for T in np.arange(60, 241, 10.0):
        n = int(round(NL(T + np.pi/w) - NL(T - np.pi/w))) + 1
        x = np.asarray(design.designed_positions(n, w, rng)); G = zside.gram([(x, T)], w); Q = Qline(Z, x, w, T); g = Z[np.argmin(abs(Z - T))]
        for k in (1, 2):
            S = white(G**k); e = tolerance(Q, S, k); d = dcrit_k(Q, g, x, w, T, S, k)
            res[k]['E'].append(e)
            if d: res[k]['D'].append(d); res[k]['C'].append(e/d**2)
    out[name] = {k: dict(tol=float(np.median(v['E'])), tol_min=float(np.min(v['E'])), d=float(np.median(v['D'])), heard=len(v['D']), score=float(np.median(v['C']))) for k, v in res.items()}
    o = out[name]
    print(f"{name:11s}: plain tol {o[1]['tol']:.3f} (weakest {o[1]['tol_min']:.3f}) d {o[1]['d']:.3f} score {o[1]['score']:.2f} | squared tol {o[2]['tol']:.3f} (weakest {o[2]['tol_min']:.3f}) d {o[2]['d']:.3f} score {o[2]['score']:.2f} | gain {o[2]['score']/o[1]['score']:.2f}x", flush=True)
json.dump(out, open('cousins.json', 'w'), indent=1)
