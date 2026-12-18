"""Counterexample hunt, property 2 hard half (2026-12-18): simulated annealing over GL(4,2)^3 for A (x) B, looking for a basis whose
support prices below Hm(A) + Hm(B). Equal weights. Candidates below the sum are re-priced (30 restarts) and certified with the
Q-certificate (cert_ub.ub, an upper bound on Hc of that support)."""
import itertools, json, sys, time, numpy as np
exec(open("fastprice.py").read())
Hm = {"EPR12": 1.0, "EPR13": 1.0, "EPR23": 1.0, "W": 1.3774437510817341, "GHZ": 1.5}
def mk(cells):
    T = np.zeros((2, 2, 2), int)
    for c in cells: T[c] = 1
    return T
TEN = {"EPR12": mk([(0, 0, 0), (1, 1, 0)]), "EPR13": mk([(0, 0, 0), (1, 0, 1)]), "EPR23": mk([(0, 0, 0), (0, 1, 1)]),
       "W": mk([(0, 0, 1), (0, 1, 0), (1, 0, 0)]), "GHZ": mk([(0, 0, 0), (1, 1, 1)])}
def prod(A, B):
    T = np.zeros((4, 4, 4), int)
    for a1, b1, c1 in itertools.product(range(2), repeat=3):
        for a2, b2, c2 in itertools.product(range(2), repeat=3):
            T[2 * a1 + a2, 2 * b1 + b2, 2 * c1 + c2] = A[a1, b1, c1] * B[a2, b2, c2]
    return T
cells = list(itertools.product(range(4), repeat=3))
cache = {}
def price(T, g):
    U = np.einsum('ai,bj,ck,ijk->abc', g[0], g[1], g[2], T) % 2
    key = U.astype(bool).tobytes()
    if key not in cache:
        S = [c for c in cells if U[c]]; cache[key] = hc_fast(S, restarts=8, seed=len(S))[0] if S else 0.0
    return cache[key], U
def rand_gl(rng):
    while True:
        M = rng.integers(0, 2, (4, 4))
        if round(np.linalg.det(M)) % 2: return M
pairs = [p.split("x") for p in sys.argv[1].split(",")]; steps = int(sys.argv[2]); chains = int(sys.argv[3])
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0); out = []
for a, b in pairs:
    T = prod(TEN[a], TEN[b]); target = Hm[a] + Hm[b]; t0 = time.time(); best_all = (9, None)
    for ch in range(chains):
        g = [np.eye(4, dtype=int) for _ in range(3)] if ch == 0 else [rand_gl(rng) for _ in range(3)]
        cur, _ = price(T, g); best = (cur, [x.copy() for x in g])
        for s in range(steps):
            temp = 0.15 * (1 - s / steps) + 1e-3
            v = rng.integers(3); i, j = rng.choice(4, 2, replace=False)
            g2 = [x.copy() for x in g]; g2[v][i] = (g2[v][i] + g2[v][j]) % 2
            new, _ = price(T, g2)
            if new <= cur or rng.random() < np.exp((cur - new) / temp): g, cur = g2, new
            if cur < best[0] - 1e-9:
                _, Ub = price(T, g); Sb = [c for c in cells if Ub[c]]
                cur = max(cur, hc_fast(Sb, restarts=24, seed=7)[0]); cache[Ub.astype(bool).tobytes()] = cur
                if cur < best[0]: best = (cur, [x.copy() for x in g])
        if best[0] < best_all[0]: best_all = best
    val, gb = best_all; _, U = price(T, gb); S = [c for c in cells if U[c]]
    strong = hc_fast(S, restarts=30, seed=5)[0]
    rec = dict(pair=f"{a}x{b}", target=target, best_fast=val, best_strong=strong, n_cells=len(S), secs=round(time.time() - t0))
    if strong < target - 1e-6:
        exec(open("cert_ub.py").read().split("# Two-sided")[0]); u, _ = ub(S, (4, 4, 4), [0.5] * 3, restarts=4)
        rec["cert_UB"] = u; rec["COUNTEREXAMPLE"] = bool(u < target - 1e-9); rec["support"] = S
    print(rec, flush=True); out.append(rec)
json.dump(out, open(f"hunt_p2_{sys.argv[4] if len(sys.argv) > 4 else 0}.json", "w"))
