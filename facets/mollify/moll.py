# Mollified facets (zero side): g_k(u) = sum_{n<=y} a_n f_k(u - log n), a_n = mu(n) P(log(y/n)/log y) n^{-1/2}, P(x)=x.
# Legit test functions (finite combos of shifted bumps), so Q(g) is still Weil's form. On the zero side each zero's
# column gets the factor M(z) = sum a_n n^{z}: on-line zeros see |M(1/2 - i gamma)|, an off-line one n^{+d} amplified.
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); sys.path.insert(0, '../heat'); import zside, design
src = open('../heat/heatfacets.py').read()
exec(src.split("w = 1.0; out = {}")[0].replace("exec(open('heat.py').read().split(\"mid = slice\")[0])", "Z0 = zside.Z"))
def mu(n):
    r, p, m = 1, 2, n
    while p*p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0: return 0
            r = -r
        p += 1
    return -r if m > 1 else r
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
w = 1.0; out = {}
for y in [1, 3, 6, 12]:
    ns = [n for n in range(1, y + 1) if mu(n) != 0]
    a = np.array([mu(n)*(np.log(y/n)/np.log(y) if y > 1 else 1.0)/np.sqrt(n) for n in ns])
    keep = np.abs(a) > 1e-12; ns = [n for n, k in zip(ns, keep) if k]; a = a[keep]
    rng = np.random.default_rng(9); R, D, C = [], [], []
    for T in np.arange(300, 1601, 50.0):
        nb = int(round(design.count_in_window(T, w))) + 1
        x = design.designed_positions(nb, w, rng)
        X = np.concatenate([x + np.log(n) for n in ns])          # all shifted bumps
        A = np.zeros((len(X), nb))
        for j, an in enumerate(a): A[j*nb:(j+1)*nb, :] = an*np.eye(nb)
        Gm = A.T @ zside.gram([(X, T)], w) @ A; S = white(Gm)
        Qm = A.T @ Qline(Z0, X, w, T) @ A; g = Z0[np.argmin(abs(Z0 - T))]
        e = la.eigvalsh(S.T @ Qm @ S)
        r = lambda dd: la.eigvalsh(S.T @ (Qm + A.T @ Qplant(g, dd, X, w, T) @ A) @ S)[0]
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
    out[y] = dict(ns=ns, room=float(np.median(R)), d=float(np.median(D)) if D else None, heard=len(D), n=len(R), ratio=float(np.median(C)) if C else None)
    print(f'y = {y:2d} (n in {ns}): relative room {np.median(R):.4f} | heard {len(D)}/{len(R)}' +
          (f' at d {np.median(D):.3f} | room/d^2 {np.median(C):.2f}' if D else ''), flush=True)
json.dump(out, open('moll.json', 'w'), indent=1)
