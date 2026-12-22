# Error tolerance (tol.py measure) for the plain and flipped towers, k = 2..4.
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
exec(open('tower.py').read().split("w = 1.0; out = {}")[0].split("def white")[1].join(["def white", ""]) if False else "")
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
def power(M, k, flip):
    n = len(M); rev = np.arange(n)[::-1]; P = np.ones_like(M)
    for j in range(k):
        s = rev if (flip and j % 2 == 1) else np.arange(n)
        P = P*M[np.ix_(s, s)]
    return P
tw = json.load(open('tower.json')); w = 1.0; out = {}
for flip in (False, True):
    for k in (1, 2, 3, 4):
        if flip and k == 1: continue
        rng = np.random.default_rng(9); E = []
        for T in np.arange(300, 1601, 50.0):
            n = int(round(design.count_in_window(T, w))) + 1
            x = design.designed_positions(n, w, rng); G = zside.gram([(x, T)], w); S = white(power(G, k, flip))
            Q = Qline(Z0, x, w, T); m = np.abs(Q).max(); lam = la.eigvalsh(S.T @ power(Q, k, flip) @ S)[0]; s2 = la.norm(S, 2)**2
            A = np.abs(Q)
            f = lambda eps: s2*la.norm(power(A + eps*m, k, flip) - power(A, k, flip)) - lam
            lo, hi = 0.0, 1.0
            if f(hi) < 0: E.append(hi); continue
            for _ in range(50):
                mid = (lo + hi)/2
                if f(mid) < 0: lo = mid
                else: hi = mid
            E.append(lo)
        key = f"{'flip' if flip else 'plain'}{k}"; d = tw[key]['d']
        out[key] = dict(eps=float(np.median(E)), eps_min=float(np.min(E)), d=d, eps_per_d2=float(np.median(E))/d**2)
        print(f"{key:6s}: tolerance median {np.median(E):.4f} weakest {np.min(E):.4f} | heard at d {d:.3f} | tolerance/d^2 {np.median(E)/d**2:.2f}", flush=True)
json.dump(out, open('towertol.json', 'w'), indent=1)
