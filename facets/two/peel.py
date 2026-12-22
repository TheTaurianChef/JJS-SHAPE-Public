import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design, pside
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
exec(open('combs.py').read().split("rng = np.random")[0].split("w = 1.0; PR")[0])
w = 1.0
def part(x, T, p):
    dl = x[:, None] - x[None, :]; ud, inv = np.unique(np.round(np.abs(dl), 12), return_inverse=True)
    lp = math.log(p); top = max(x) - min(x) + 2*w; ks = np.arange(1, int(top/lp) + 2)
    LN = ks*lp; WT = lp/np.exp(LN/2); acc = np.zeros(len(ud))
    for i, s in enumerate(ud):
        acc[i] = np.sum(WT*pside.K(LN - s, w, T))
        if s < 2*w: acc[i] += np.sum(WT*pside.K(LN + s, w, T))
    return acc[inv].reshape(len(x), len(x))
sets = {'plain': [], 'peel 2': [2], 'peel 2,3': [2, 3], 'peel 2,3,5,7': [2, 3, 5, 7]}
res = {k: dict(R=[], D=[], C=[], share=[]) for k in sets}
rng = np.random.default_rng(9)
for T in np.arange(300, 1601, 50.0):
    n = int(round(design.count_in_window(T, w))) + 1
    x = np.sort(np.asarray(design.designed_positions(n, w, rng))); G = zside.gram([(x, T)], w)
    Q = Qline(Z0, x, w, T); g = Z0[np.argmin(abs(Z0 - T))]
    for name, ps in sets.items():
        P = sum((part(x, T, p) for p in ps), np.zeros_like(Q)); Qp = Q + P
        r = lambda dd: la.eigh(Qp + Qplant(g, dd, x, w, T), G, eigvals_only=True)[0]
        e = la.eigh(Qp, G, eigvals_only=True); dc = None
        if e[0] > 0 and r(0.45) < 0:
            lo, hi = 1e-4, 0.45
            for _ in range(24):
                m = (lo + hi)/2
                if r(m) < 0: hi = m
                else: lo = m
            dc = hi
        res[name]['R'].append(e[0]); res[name]['share'].append(la.norm(P, 2)/la.norm(Qp, 2))
        if dc: res[name]['D'].append(dc); res[name]['C'].append(e[0]/dc**2)
out = {}
for name, v in res.items():
    R = np.array(v['R'])
    out[name] = dict(room_median=float(np.median(R)), room_min=float(R.min()), negative=int((R < 0).sum()),
                     d=float(np.median(v['D'])) if v['D'] else None, heard=len(v['D']), ratio=float(np.median(v['C'])) if v['C'] else None,
                     exact_share=float(np.median(v['share'])))
    o = out[name]
    print(f"{name:13s}: room median {o['room_median']:.3f} min {o['room_min']:+.3f} (negative {o['negative']}/27) | heard {o['heard']} at d {o['d']:.3f} | room/d^2 {o['ratio']:.1f} | exact piece {100*o['exact_share']:.0f}% of the matrix", flush=True)
json.dump(out, open('peel.json', 'w'), indent=1)
