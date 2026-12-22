import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
w = 1.0; out = {}
def run(wts, label):
    rng = np.random.default_rng(9); R, D, C, P = [], [], [], []
    for T in np.arange(300, 901, 50.0):
        n = int(round(design.count_in_window(T, w))) + 1
        x = design.designed_positions(n, w, rng); g = Z0[np.argmin(abs(Z0 - T))]
        hs = [(a, h) for a, h in zip(wts, (0.0, T, 2*T)) if a]
        G = sum(a*zside.gram([(x, h)], w) for a, h in hs); Q = sum(a*Qline(Z0, x, w, h) for a, h in hs)
        def r(dd):
            Qp = Q + sum(a*Qplant(g, dd, x, w, h) for a, h in hs)
            return la.eigh(Qp, G, eigvals_only=True)[0]
        e = la.eigh(Q, G, eigvals_only=True); dc = None
        if r(0.45) < 0:
            lo, hi = 1e-4, 0.45
            for _ in range(24):
                m = (lo + hi)/2
                if r(m) < 0: hi = m
                else: lo = m
            dc = hi
        R.append(e[0]/e.mean()); P.append(e[0])
        if dc: D.append(dc); C.append(e[0]/e.mean()/dc**2)
    out[label] = dict(room=float(np.median(R)), absroom=float(np.median(P)), d=float(np.median(D)) if D else None, heard=len(D), n=len(R), ratio=float(np.median(C)) if C else None)
    print(f"{label:10s}: rel room {np.median(R):.4f} (abs {np.median(P):.3f}) | heard {len(D)}/{len(R)}" + (f" at d {np.median(D):.3f} | room/d^2 {np.median(C):.2f}" if D else ""), flush=True)
run((0, 1, 0), 'plain')
run((3, 4, 1), '3-4-1')
run((0, 4, 1), '0-4-1')
run((3, 4, 0), '3-4-0')
json.dump(out, open('dlvp.json', 'w'), indent=1)
