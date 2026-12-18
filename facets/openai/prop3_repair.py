"""Repaired price Hbar (2026-12-18): min over bases over extension fields. For the pencil from f = x^3 - x - 1: wherever f has
3 distinct roots in a field F (every p != 23 after a finite extension), the pencil is GL(3)xGL(3)xGL(2)-equivalent over F to the
CANONICAL form D = e0e0(1,0) + e1e1(0,1) + e2e2(1,1) (eigenvalues sent to 0, inf, 1 by PGL(2), which is 3-transitive), and D is
defined over F_2. So Hbar_p is the same at every good prime iff Hm(D) does not change when the field grows.
Check: Hm(D) over F_2 EXHAUSTIVE (all 169,344 bases, inclusion-minimal supports), over F_3 (all of GL(3,3) at site 0 against random
(g1, g2) at the other sites), and over F_5 (random bases). Compare with the support price of D itself (2.0573)."""
import itertools, numpy as np, sys, json
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims])); bitw = (1 << np.arange(18)).astype(np.int64)
D = np.zeros(dims, int); D[0, 0, 0] = 1; D[1, 1, 1] = 1; D[2, 2, 0] = 1; D[2, 2, 1] = 1
pc = {}
def price_mask(m, r=18):
    if m not in pc: pc[m] = Hc([c for k, c in enumerate(cells) if (m >> k) & 1], restarts=r, seed=bin(m).count("1"))[0]
    return pc[m]
def gl(n, p): return [np.array(m).reshape(n, n) for m in itertools.product(range(p), repeat=n*n) if round(np.linalg.det(np.array(m).reshape(n, n))) % p]
def minimal(masks):
    out = []
    for m in sorted(masks, key=lambda q: bin(q).count("1")):
        if not any((m & q) == q for q in out): out.append(m)
    return out
res = {}
for p, n_pairs in ((2, None), (3, 300), (5, 300)):
    G3 = gl(3, p) if p <= 3 else None; G2 = gl(2, p); rng = np.random.default_rng(p); masks = set()
    if p == 2:
        G3s = np.stack(G3)
        for g1 in G3:
            for g2 in G2:
                U = np.einsum('nai,bj,ck,ijk->nabc', G3s, g1, g2, D) % p; masks.update(((U.reshape(len(G3), 18) != 0) * bitw).sum(1).tolist())
    elif p == 3:
        G3s = np.stack(G3)
        for _ in range(n_pairs):
            g1 = G3[rng.integers(len(G3))]; g2 = G2[rng.integers(len(G2))]
            U = np.einsum('nai,bj,ck,ijk->nabc', G3s, g1, g2, D) % p; masks.update(((U.reshape(len(G3), 18) != 0) * bitw).sum(1).tolist())
    else:
        def rg(n):
            while True:
                M = rng.integers(0, p, (n, n))
                if round(np.linalg.det(M)) % p: return M
        for _ in range(n_pairs * 200):
            U = np.einsum('ai,bj,ck,ijk->abc', rg(3), rg(3), rg(2), D) % p; masks.add(int(((U.reshape(18) != 0) * bitw).sum()))
    mins = minimal(masks); best = min(price_mask(m) for m in mins)
    res[p] = dict(supports=len(masks), minimal=len(mins), Hm_D=best)
    print(f"F_{p}: {len(masks)} supports seen, {len(mins)} minimal; min price of D = {best:.4f}", flush=True)
print("support price of D itself:", round(price_mask(int(((D.reshape(18) != 0) * bitw).sum()), 25), 4), "| non-split pencil over F_2: 2.0703")
json.dump({str(k): v for k, v in res.items()}, open("prop3_repair.json", "w"))
