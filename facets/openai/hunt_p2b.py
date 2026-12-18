"""Property 2 hunt, batch 2 (2026-12-18). General dims/weights over F_2. Factor prices Hm exhaustive over all bases (small factors);
product searched by annealing over GL(D1) x GL(D2) x GL(D3) (elementary row operations)."""
import itertools, json, sys, time, numpy as np
exec(open("fastprice.py").read())
def gl(n):
    return [np.array(m).reshape(n, n) for m in itertools.product(range(2), repeat=n * n) if round(np.linalg.det(np.array(m).reshape(n, n))) % 2]
def strong(S, w):
    S = list(S); n = len(S)
    if n <= 1: return 0.0
    best = hc_fast(S, restarts=30, seed=3, w=w)[0]; G = _groups(S)
    for m in range(2, min(5, n + 1)):
        for sub in itertools.combinations(range(n), m):
            P = np.zeros(n); P[list(sub)] = 1 / m; best = max(best, _val_grad(P, G, w)[0])
    return best
def Hm_exhaustive(A, w):
    d = A.shape; Gs = [gl(n) for n in d]; masks = set(); cells = list(itertools.product(*[range(n) for n in d]))
    for g1 in Gs[0]:
        for g2 in Gs[1]:
            for g3 in Gs[2]:
                U = np.einsum('ai,bj,ck,ijk->abc', g1, g2, g3, A) % 2; masks.add(U.astype(bool).tobytes())
    sups = [frozenset(c for c in cells if np.frombuffer(m, dtype=bool).reshape(d)[c]) for m in masks]
    sups.sort(key=len); mins = []
    for s in sups:
        if not any(q <= s for q in mins): mins.append(s)
    return min(strong(sorted(s), w) for s in mins)
def kron(*Ts):
    T = Ts[0]
    for B in Ts[1:]:
        T = np.einsum('abc,def->adbecf', T, B).reshape(T.shape[0] * B.shape[0], T.shape[1] * B.shape[1], T.shape[2] * B.shape[2])
    return T
def mk(d, cells):
    T = np.zeros(d, int)
    for c in cells: T[c] = 1
    return T
W = mk((2, 2, 2), [(0, 0, 1), (0, 1, 0), (1, 0, 0)]); GHZ = mk((2, 2, 2), [(0, 0, 0), (1, 1, 1)])
def anneal(T, w, target, steps, chains, rng, label):
    D = T.shape; cells = list(itertools.product(*[range(n) for n in D])); cache = {}
    def price(g, r=8):
        U = np.einsum('ai,bj,ck,ijk->abc', g[0], g[1], g[2], T) % 2; key = U.astype(bool).tobytes()
        if key not in cache:
            S = [c for c in cells if U[c]]; cache[key] = hc_fast(S, restarts=r, seed=len(S), w=w)[0] if S else 0.0
        return cache[key], U
    def rgl(n):
        while True:
            M = rng.integers(0, 2, (n, n))
            if round(np.linalg.det(M)) % 2: return M
    best_all = (9, None); t0 = time.time()
    for ch in range(chains):
        g = [np.eye(n, dtype=int) for n in D] if ch == 0 else [rgl(n) for n in D]
        cur, _ = price(g); best = (cur, [x.copy() for x in g])
        for s in range(steps):
            temp = 0.15 * (1 - s / steps) + 1e-3; v = rng.integers(3); i, j = rng.choice(D[v], 2, replace=False)
            g2 = [x.copy() for x in g]; g2[v][i] = (g2[v][i] + g2[v][j]) % 2; new, _ = price(g2)
            if new <= cur or rng.random() < np.exp((cur - new) / temp): g, cur = g2, new
            if cur < best[0] - 1e-9:
                _, Ub = price(g); Sb = [c for c in cells if Ub[c]]
                cur = max(cur, hc_fast(Sb, restarts=24, seed=7, w=w)[0]); cache[Ub.astype(bool).tobytes()] = cur
                if cur < best[0]: best = (cur, [x.copy() for x in g])
        if best[0] < best_all[0]: best_all = best
    val, gb = best_all; _, U = price(gb); S = [c for c in cells if U[c]]
    rec = dict(case=label, w=list(w), target=target, best=val, cells=len(S), secs=round(time.time() - t0))
    if val < target - 1e-6:
        hard = max(val, hc_fast(S, restarts=400, seed=11, w=w)[0]); rec["hard"] = hard
        if hard < target - 1e-6:
            exec(open("cert_ub.py").read().split("# Two-sided")[0], globals()); u, _ = ub(S, D, list(w), restarts=4)
            rec["cert_UB"] = u; rec["COUNTEREXAMPLE"] = bool(u < target - 1e-9); rec["support"] = S
    print(rec, flush=True); return rec
job = sys.argv[1]; rng = np.random.default_rng(int(sys.argv[2])); out = []
if job == "weights":
    for w in [(0.9, 0.3, 0.6), (0.2, 1.0, 0.45)]:
        hW, hG = Hm_exhaustive(W, w), Hm_exhaustive(GHZ, w); print("weights", w, "Hm(W) %.4f Hm(GHZ) %.4f" % (hW, hG), flush=True)
        for name, A, B, t in [("WxW", W, W, 2 * hW), ("WxGHZ", W, GHZ, hW + hG), ("GHZxGHZ", GHZ, GHZ, 2 * hG)]:
            out.append(anneal(kron(A, B), w, t, 400, 2, rng, name))
else:
    w = (0.5, 0.5, 0.5); hW = Hm_exhaustive(W, w); found = 0
    while found < 2:   # two random 3x2x2 factors strictly between the 2x2x2 values and the 3x2x2 ceiling
        A = (rng.random((3, 2, 2)) < 0.45).astype(int)
        if not A.any(): continue
        hA = Hm_exhaustive(A, w)
        if 1.5 < hA < 1.78:
            found += 1; cells = [tuple(int(x) for x in c) for c in zip(*np.nonzero(A))]
            print("factor", cells, "Hm %.4f" % hA, flush=True)
            out.append(anneal(kron(A, W), w, hA + hW, 500, 2, rng, f"A{found}xW"))
    out.append(anneal(kron(W, W, W), w, 3 * hW, 250, 2, rng, "WxWxW"))
json.dump(out, open(f"hunt_p2b_{job}.json", "w"), default=float)
