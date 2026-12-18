"""Property 2 hunt, batch 3 (2026-12-18): walks start from the product of the factors' best bases."""
import itertools, json, sys, time, numpy as np
src = open("hunt_p2b.py").read().split("job = sys.argv[1]")[0]; exec(src)
def best_basis(A, w):
    d = A.shape; Gs = [gl(n) for n in d]; cells = list(itertools.product(*[range(n) for n in d])); seen = {}; best = (9, None)
    for g1 in Gs[0]:
        for g2 in Gs[1]:
            for g3 in Gs[2]:
                U = np.einsum('ai,bj,ck,ijk->abc', g1, g2, g3, A) % 2; key = U.astype(bool).tobytes()
                if key in seen: continue
                S = [c for c in cells if U[c]]; v = hc_fast(S, restarts=8, seed=1, w=w)[0]; seen[key] = v
                if v < best[0]: best = (v, (g1, g2, g3))
    return best
def kron_mats(*Ms):
    M = Ms[0]
    for B in Ms[1:]: M = np.kron(M, B)
    return M
A1 = mk((3, 2, 2), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1)])
A2 = mk((3, 2, 2), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1)])
w = (0.5, 0.5, 0.5); rng = np.random.default_rng(int(sys.argv[2])); out = []
fac = {"A1": A1, "A2": A2, "W": W, "GHZ": GHZ}; bb = {}
for k, A in fac.items():
    v, g = best_basis(A, w); bb[k] = (v, g); print(k, "best-basis price %.4f" % v, flush=True)
cases = {"a": [("A1", "W"), ("A2", "W"), ("A1", "A2")], "b": [("W", "W", "GHZ")]}[sys.argv[1]]
for names in cases:
    T = kron(*[fac[n] for n in names]); target = sum(bb[n][0] for n in names)
    g0 = [kron_mats(*[bb[n][1][v] for n in names]) % 2 for v in range(3)]
    # anneal with chain 0 started at g0 (patch: temporarily replace identity start)
    D = T.shape; T0 = np.einsum('ai,bj,ck,ijk->abc', g0[0], g0[1], g0[2], T) % 2
    print("start value (product of best bases):", round(hc_fast([c for c in itertools.product(*[range(n) for n in D]) if T0[c]], restarts=24, seed=2)[0], 4), "target", round(target, 4), flush=True)
    out.append(anneal(T0, w, target, 500 if len(names) == 2 else 250, 3, rng, "x".join(names)))
json.dump(out, open(f"hunt_p2c_{sys.argv[1]}.json", "w"), default=float)
