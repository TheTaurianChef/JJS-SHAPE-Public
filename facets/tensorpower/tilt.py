import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
w = 1.0; out = {}
for eta in (0.0, 0.25, 0.5, 1.0):
    rng = np.random.default_rng(9); res = []
    for T in np.arange(300, 1601, 100.0):
        n = int(round(design.count_in_window(T, w))) + 1
        x = np.asarray(design.designed_positions(n, w, rng)); c = x.mean(); D = np.diag(np.exp(-eta*(x - c)))
        G = zside.gram([(x, T)], w); Q = Qline(Z0, x, w, T); g = Z0[np.argmin(abs(Z0 - T))]
        row = []
        for M in (G, D @ G @ D):
            r = lambda dd: la.eigh(D @ (Q + Qplant(g, dd, x, w, T)) @ D, M, eigvals_only=True)[0]
            lo, hi = 1e-5, 0.45
            if r(hi) >= 0: row += [la.eigh(D @ Q @ D, M, eigvals_only=True)[0], None]; continue
            for _ in range(30):
                m = (lo + hi)/2
                if r(m) < 0: hi = m
                else: lo = m
            row += [la.eigh(D @ Q @ D, M, eigvals_only=True)[0], hi]
        res.append(row)
    a = np.array([[v if v is not None else np.nan for v in rr] for rr in res])
    out[eta] = dict(room_untiltedG=float(np.nanmedian(a[:, 0])), d_untiltedG=float(np.nanmedian(a[:, 1])),
                    room_tiltedG=float(np.nanmedian(a[:, 2])), d_tiltedG=float(np.nanmedian(a[:, 3])))
    print(f"eta {eta}: vs plain Gram room {np.nanmedian(a[:,0]):.4f} heard at d {np.nanmedian(a[:,1]):.4f} | vs tilted Gram room {np.nanmedian(a[:,2]):.4f} heard at d {np.nanmedian(a[:,3]):.4f}", flush=True)
json.dump(out, open('tilt.json', 'w'), indent=1)
