"""Property 3 at the next size (2026-12-18). 3x3x2 pencil T = I (x) e0 + C (x) e1, C = companion matrix of f(x) = x^3 - x - 1
(integer, irreducible over Q, discriminant -23). Over F_p the GL(3)xGL(3)xGL(2) type of T follows how f factors mod p
(three roots: diagonalizable; root + irreducible quadratic; irreducible cubic; repeated roots at p = 23). By Chebotarev each
pattern occurs at a positive share of primes, so if Hm depends on the pattern, H_p differs from the generic value at infinitely
many primes and no product formula can hold. Ceiling here (equal weights) = (2 log2 3 + 1)/2 = 2.085, so nothing is forced.
Hm_p estimated by greedy descent over bases (add c * row i to row j, all sites) from many random starts (an upper bound).
Usage: python3 prop3_pencil.py P1,P2,..."""
import itertools, numpy as np, sys, json, time
primes = [int(x) for x in sys.argv[1].split(",")]
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
dims = (3, 3, 2); cells = list(itertools.product(*[range(d) for d in dims]))
C = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0]])          # companion of x^3 - x - 1 (x^3 = x + 1)
T = np.zeros(dims, int); T[:, :, 0] = np.eye(3, dtype=int); T[:, :, 1] = C
pc = {}
def price(S):
    k = tuple(sorted(S))
    if k not in pc: pc[k] = Hc(list(k), restarts=4, seed=len(k))[0]
    return pc[k]
def pattern(p):
    roots = [x for x in range(p) if (x**3 - x - 1) % p == 0]
    if p == 23: return "repeated root"
    return {3: "three roots", 1: "root + quadratic", 0: "irreducible"}[len(roots)]
def supp(g): U = np.einsum('ai,bj,ck,ijk->abc', g[0], g[1], g[2], T) % P; return [c for c in cells if U[c]]
def rand_gl(n):
    while True:
        M = rng.integers(0, P, (n, n))
        if round(np.linalg.det(M)) % P: return M
out = {}
for P in primes:
    rng = np.random.default_rng(P); ops = [(s, i, j, c) for s, n in enumerate(dims) for i in range(n) for j in range(n) if i != j for c in range(1, P)]
    best = (9.0, None); t0 = time.time(); starts = 0
    while time.time() - t0 < 150:
        g = [np.eye(n, dtype=int) for n in dims] if starts == 0 else [rand_gl(n) for n in dims]
        starts += 1; cur = price(supp(g)); improved = True
        while improved:
            improved = False
            for k in rng.permutation(len(ops)):
                s, i, j, c = ops[k]; g2 = [x.copy() for x in g]; g2[s][j] = (g2[s][j] + c * g2[s][i]) % P
                v = price(supp(g2))
                if v < cur - 1e-6: g, cur, improved = g2, v, True; break
        if cur < best[0]: best = (cur, supp(g))
    careful = Hc(best[1], restarts=12, seed=9)[0]
    out[P] = dict(pattern=pattern(P), Hm=careful, support=[list(c) for c in best[1]], starts=starts)
    print(f"p = {P:3d}  {pattern(P):18s}  Hm ~ {careful:.4f}  (best support {len(best[1])} cells, {starts} starts)", flush=True)
json.dump(out, open("prop3_pencil_" + "_".join(map(str, primes)) + ".json", "w"), default=float)
