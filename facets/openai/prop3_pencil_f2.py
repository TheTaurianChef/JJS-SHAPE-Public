"""Exhaustive Hm over F_2 for the pencil I (x) e0 + C (x) e1, C = companion of x^3 - x - 1 (IRREDUCIBLE mod 2). All bases
GL(3,2) x GL(3,2) x GL(2,2) = 169,344; every distinct support priced. Compare with the SPLIT normal form (diagonal pencil,
support {(0,0,0),(1,1,1),(2,2,0),(2,2,1)}) price 2.0573, which is the price at primes where f has three roots."""
import itertools, numpy as np, sys, json
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims]))
C = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0]]); T = np.zeros(dims, int); T[:, :, 0] = np.eye(3, dtype=int); T[:, :, 1] = C
def gl(n): return [np.array(m).reshape(n, n) for m in itertools.product(range(2), repeat=n*n) if round(np.linalg.det(np.array(m).reshape(n, n))) % 2]
G3, G2 = gl(3), gl(2); G3s = np.stack(G3); bitw = (1 << np.arange(18)).astype(np.int64)
masks = set()
for g1 in G3:
    for g2 in G2:
        U = np.einsum('nai,bj,ck,ijk->nabc', G3s, g1, g2, T) % 2
        masks.update(((U.reshape(len(G3), 18) != 0) * bitw).sum(1).tolist())
print(len(G3), "x", len(G3), "x", len(G2), "bases;", len(masks), "distinct supports", flush=True)
# price the smallest supports first; Hc is monotone in the support (subset => smaller), so a superset of an already priced
# support can be skipped only for lower bounds; here we price all, cheapest-first by cell count
ms = sorted(masks, key=lambda m: bin(m).count("1"))
# Hc is monotone under inclusion, so the min is attained on an inclusion-MINIMAL support
mins = []
for m in ms:
    if not any((m & q) == q for q in mins): mins.append(m)
print(len(mins), "inclusion-minimal supports; cell counts", sorted({bin(q).count('1') for q in mins}), flush=True)
ms = mins
best = (9, None); vals = []
for m in ms:
    S = [c for k, c in enumerate(cells) if (m >> k) & 1]
    v = Hc(S, restarts=18, seed=bin(m).count("1"))[0]; vals.append(v)
    if v < best[0]: best = (v, S)
print("min over all bases:", round(best[0], 4), "support", best[1])
careful = Hc(best[1], restarts=25, seed=3)[0]
print("careful re-price:", round(careful, 4), "| split normal form 2.0573 | ceiling 2.0850")
json.dump(dict(n_supports=len(masks), Hm=careful, support=[list(c) for c in best[1]], min_cells=bin(ms[0]).count("1")), open("prop3_pencil_f2.json", "w"))
