import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; out = {}
for k in [1, 2, 3, 4, 5]:
    rng = np.random.default_rng(9); R, D, C = [], [], []
    for T in np.arange(300, 1601, 50.0):
        n = int(round(design.count_in_window(T, w))) + 1
        x = design.designed_positions(n, w, rng); G = zside.gram([(x, T)], w); S = white(G**k)
        Q = Qline(Z0, x, w, T); g = Z0[np.argmin(abs(Z0 - T))]
        e = la.eigvalsh(S.T @ (Q**k) @ S)
        r = lambda dd: la.eigvalsh(S.T @ ((Q + Qplant(g, dd, x, w, T))**k) @ S)[0]
        dc = None
        if r(0.45) < 0:
            lo, hi = 1e-4, 0.45
            for _ in range(24):
                m = (lo + hi)/2
                if r(m) < 0: hi = m
                else: lo = m
            dc = hi
        R.append(e[0]/e.mean())
        if dc: D.append(dc); C.append(e[0]/e.mean()/dc**2)
    out[k] = dict(room=float(np.median(R)), d=float(np.median(D)) if D else None, heard=len(D), n=len(R), ratio=float(np.median(C)) if C else None)
    print(f'k = {k}: relative room {np.median(R):.4f} | off-line zero heard in {len(D)}/{len(R)} facets' +
          (f', at d >= {np.median(D):.3f} | room/d^2 {np.median(C):.2f}' if D else ''), flush=True)
json.dump(out, open('tpow.json', 'w'), indent=1)
