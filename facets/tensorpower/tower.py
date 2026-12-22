import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
def power(M, k, flip):
    n = len(M); rev = np.arange(n)[::-1]; P = np.ones_like(M)
    for j in range(k):
        s = rev if (flip and j % 2 == 1) else np.arange(n)
        P = P*M[np.ix_(s, s)]
    return P
w = 1.0; out = {}
for flip in (False, True):
    for k in range(1, 7):
        if flip and k == 1: continue
        rng = np.random.default_rng(9); R, A, D, C = [], [], [], []
        for T in np.arange(300, 1601, 50.0):
            n = int(round(design.count_in_window(T, w))) + 1
            x = design.designed_positions(n, w, rng); G = zside.gram([(x, T)], w); S = white(power(G, k, flip))
            Q = Qline(Z0, x, w, T); g = Z0[np.argmin(abs(Z0 - T))]
            e = la.eigvalsh(S.T @ power(Q, k, flip) @ S)
            r = lambda dd: la.eigvalsh(S.T @ power(Q + Qplant(g, dd, x, w, T), k, flip) @ S)[0]
            dc = None
            if r(0.45) < 0:
                lo, hi = 1e-4, 0.45
                for _ in range(24):
                    m = (lo + hi)/2
                    if r(m) < 0: hi = m
                    else: lo = m
                dc = hi
            R.append(e[0]/e.mean()); A.append(max(e[0], 0)**(1/k))
            if dc: D.append(dc); C.append(e[0]/e.mean()/dc**2)
        key = f"{'flip' if flip else 'plain'}{k}"
        out[key] = dict(room=float(np.median(R)), amort=float(np.median(A)), d=float(np.median(D)) if D else None, heard=len(D), n=len(R), ratio=float(np.median(C)) if C else None)
        print(f"{key:6s}: rel room {np.median(R):.4f} | amortized room {np.median(A):.4f} | heard {len(D)}/{len(R)}" + (f" at d {np.median(D):.3f} | room/d^2 {np.median(C):.2f}" if D else ""), flush=True)
json.dump(out, open('tower.json', 'w'), indent=1)
