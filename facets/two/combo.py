import sys, math, json, itertools, numpy as np, scipy.linalg as la
exec(open('peel.py').read().split("sets = {")[0])
subsets = [s for r in range(5) for s in itertools.combinations([2, 3, 5, 7], r)]
def white(G):
    gv, gV = la.eigh(G); k = gv > 1e-10*gv.max(); return gV[:, k]/np.sqrt(gv[k])
def power(M, k, flip):
    n = len(M); rev = np.arange(n)[::-1]; P = np.ones_like(M)
    for j in range(k):
        s = rev if (flip and j % 2 == 1) else np.arange(n)
        P = P*M[np.ix_(s, s)]
    return P
def tolerance(Qp, S, k, flip):
    A = np.abs(Qp); m = A.max(); lam = la.eigvalsh(S.T @ power(Qp, k, flip) @ S)[0]; s2 = la.norm(S, 2)**2
    if lam <= 0: return 0.0
    f = lambda eps: s2*la.norm(power(A + eps*m, k, flip) - power(A, k, flip)) - lam
    lo, hi = 0.0, 1.0
    if f(hi) < 0: return 1.0
    for _ in range(40):
        mid = (lo + hi)/2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return lo
def member(c, rng, peel, k, flip, g):
    n = int(round(design.count_in_window(c, w))) + 1
    x = np.sort(np.asarray(design.designed_positions(n, w, rng))); G = zside.gram([(x, c)], w); S = white(power(G, k, flip))
    Q = Qline(Z0, x, w, c); parts = {p: part(x, c, p) for p in (2, 3, 5, 7)} if peel else {}
    room = lambda Qp: la.eigvalsh(S.T @ power(Qp, k, flip) @ S)[0]
    best = max(subsets, key=lambda s: room(Q + sum((parts[p] for p in s), np.zeros_like(Q)))) if peel else ()
    Qp = Q + sum((parts[p] for p in best), np.zeros_like(Q))
    hears = lambda dd: la.eigvalsh(S.T @ power(Qp + Qplant(g, dd, x, w, c), k, flip) @ S)[0] < 0
    return tolerance(Qp, S, k, flip), hears
def dcrit(hears_list):
    if not any(h(0.45) for h in hears_list): return None
    lo, hi = 1e-4, 0.45
    for _ in range(22):
        m = (lo + hi)/2
        if any(h(m) for h in hears_list): hi = m
        else: lo = m
    return hi
variants = [('single plain', False, False, 1, False), ('single squared', False, False, 2, False),
            ('single squared+flip', False, False, 2, True), ('single peel+squared+flip', False, True, 2, True),
            ('trio plain', True, False, 1, False), ('trio squared', True, False, 2, False),
            ('trio squared+flip', True, False, 2, True), ('trio peel+squared+flip', True, True, 2, True),
            ('trio peel plain', True, True, 1, False)]
out = {}
for name, trio, peel, k, flip in variants:
    rng = np.random.default_rng(21); E, D, Sc = [], [], []
    for T in np.arange(300, 1601, 50.0):
        g = Z0[np.argmin(abs(Z0 - T))]; cs = (T - 0.5, T, T + 0.5) if trio else (T,)
        mem = [member(c, rng, peel, k, flip, g) for c in cs]
        eps = min(m[0] for m in mem); d = dcrit([m[1] for m in mem])
        E.append(eps)
        if d: D.append(d); Sc.append(eps/d**2)
    out[name] = dict(tol=float(np.median(E)), tol_min=float(np.min(E)), d=float(np.median(D)), heard=len(D), score=float(np.median(Sc)))
    o = out[name]
    print(f"{name:26s}: tolerance {o['tol']:.3f} (weakest {o['tol_min']:.3f}) | heard {o['heard']}/27 at d {o['d']:.3f} | tolerance/d^2 {o['score']:.2f}", flush=True)
json.dump(out, open('combo.json', 'w'), indent=1)
