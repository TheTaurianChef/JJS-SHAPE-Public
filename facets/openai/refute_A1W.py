"""Try hard to REFUTE non-additivity: search bases of A1 (x) W for a support priced <= 3.1130 (2026-12-18).
Moves: single elementary row op, or a burst of 2-4 ops; restarts from random bases and from the product of best bases.
Walk price: hc_fast 8 restarts; any value < 3.15 re-priced with 60 restarts before being trusted."""
import itertools, json, sys, time, numpy as np
exec(open("hunt_p2c.py").read().split("w = (0.5, 0.5, 0.5); rng")[0])
w = (0.5, 0.5, 0.5); T = kron(A1, W); D = T.shape; cells = list(itertools.product(*[range(n) for n in D]))
TARGET = 1.7356 + 1.3774437510817341 - 1e-4
rng = np.random.default_rng(int(sys.argv[1])); budget = float(sys.argv[2]); t0 = time.time(); cache = {}
def price(g):
    U = np.einsum('ai,bj,ck,ijk->abc', g[0], g[1], g[2], T) % 2; key = U.astype(bool).tobytes()
    if key not in cache:
        S = [c for c in cells if U[c]]; v = hc_fast(S, restarts=8, seed=len(S))[0]
        if v < 3.15: v = max(v, hc_fast(S, restarts=60, seed=9)[0])
        cache[key] = v
    return cache[key]
def rgl(n):
    while True:
        M = rng.integers(0, 2, (n, n))
        if round(np.linalg.det(M)) % 2: return M
vA, gA = best_basis(A1, w); vW, gW = best_basis(W, w)
g_best = [np.kron(gA[v], gW[v]) % 2 for v in range(3)]
best = (9, None); chains = 0; steps = 0
while time.time() - t0 < budget:
    g = [x.copy() for x in g_best] if chains % 3 == 0 else [rgl(n) for n in D]
    cur = price(g); chains += 1
    for s in range(800):
        temp = 0.2 * (1 - s / 800) + 1e-3; g2 = [x.copy() for x in g]
        for _ in range(rng.integers(1, 4)):
            v = rng.integers(3); i, j = rng.choice(D[v], 2, replace=False); g2[v][i] = (g2[v][i] + g2[v][j]) % 2
        new = price(g2); steps += 1
        if new <= cur or rng.random() < np.exp((cur - new) / temp): g, cur = g2, new
        if cur < best[0]: best = (cur, [x.copy() for x in g])
        if time.time() - t0 > budget: break
print(f"seed {sys.argv[1]}: chains {chains}, steps {steps}, distinct supports priced {len(cache)}, lowest {best[0]:.6f} (target {TARGET + 1e-4:.4f})", flush=True)
json.dump(dict(lowest=best[0], chains=chains, steps=steps, supports=len(cache), basis=[x.tolist() for x in best[1]]), open(f"refute_A1W_{sys.argv[1]}.json", "w"))
