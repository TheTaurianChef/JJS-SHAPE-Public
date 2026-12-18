"""Direction check at the bad prime p = 23 for the pencil of x^3 - x - 1: mod 23 f = (x-a)^2 (x-b), C is nonderogatory, so the
pencil is J2(a) + J1(b); PGL(2) on site 3 moves (a, b) to (0, 1): normal form I (x) e0 + (J2(0) + (1)) (x) e1, defined over F_2.
Exhaustive Hm over F_2 is an UPPER bound for Hbar_23. Generic value Hbar = 2.0573."""
import itertools, numpy as np, sys, json
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims]))
C = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 1]]); T = np.zeros(dims, int); T[:, :, 0] = np.eye(3, dtype=int); T[:, :, 1] = C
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
json.dump(dict(n_supports=len(masks), Hm=careful, support=[list(c) for c in best[1]], min_cells=bin(ms[0]).count("1")), open("direction_p23.json", "w"))
