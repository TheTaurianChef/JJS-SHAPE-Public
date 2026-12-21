# Is the bigger room real? Relative room drifts to 1 as Schur powers become diagonal-heavy. The fair measure is how much
# ERROR in the facet's matrix (what the prime side can't compute exactly) each power can absorb and still be certified.
# Entry errors |E_ij| <= eps * max|Q|. Then (Q+E)^(ok) - Q^(ok) is bounded entrywise by B = (|Q| + eps m)^(ok) - |Q|^(ok)
# (m = max|Q|), and ||S^T D S|| <= ||S||^2 ||B||_F. Largest eps that keeps min eig(S^T Q^(ok) S) above that bound.
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; out = {}; dval = json.load(open('tpow.json'))
for k in [1, 2, 3, 4, 5]:
    rng = np.random.default_rng(9); E = []
    for T in np.arange(300, 1601, 50.0):
        n = int(round(design.count_in_window(T, w))) + 1
        x = design.designed_positions(n, w, rng); G = zside.gram([(x, T)], w); S = white(G**k)
        Q = Qline(Z0, x, w, T); m = np.abs(Q).max(); lam = la.eigvalsh(S.T @ (Q**k) @ S)[0]; s2 = la.norm(S, 2)**2
        f = lambda eps: s2*la.norm((np.abs(Q) + eps*m)**k - np.abs(Q)**k) - lam
        lo, hi = 0.0, 1.0
        if f(hi) < 0: E.append(hi); continue
        for _ in range(50):
            mid = (lo + hi)/2
            if f(mid) < 0: lo = mid
            else: hi = mid
        E.append(lo)
    d = dval[str(k)]['d']
    out[k] = dict(eps=float(np.median(E)), eps_min=float(np.min(E)), d=d, eps_per_d2=float(np.median(E))/d**2)
    print(f'k = {k}: tolerable entry error (share of max entry) median {np.median(E):.2e}, weakest {np.min(E):.2e} | heard at d >= {d:.3f} | tolerance/d^2 {np.median(E)/d**2:.2e}', flush=True)
json.dump(out, open('tol.json', 'w'), indent=1)
