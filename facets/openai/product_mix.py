"""Property 2, hard half (2026-12-18): can a basis that MIXES the factors make A (x) B cheaper than Hm(A) + Hm(B)?
A, B are 2x2x2 over F_2; A (x) B is 4x4x4 (label (a, b) -> 2a + b). Guided search over GL(4, F_2)^3: greedy descent with
elementary row operations (add row i to row j at one site), from the product basis and from random bases, using a fast price
(few restarts); the best support found is re-priced carefully. A result below Hm(A) + Hm(B) - 1e-3 would break additivity.
Usage: python3 product_mix.py PAIRSET SEED"""
import itertools, numpy as np, sys, json, time
sys.argv = [sys.argv[0], "0.5,0.5,0.5", "0", sys.argv[2], sys.argv[1]]
exec(open("product.py").read().split("cells = list")[0])
pairset, seed = sys.argv[4], int(sys.argv[3]); rng = np.random.default_rng(seed)
F = {"W": [(0,0,1),(0,1,0),(1,0,0)], "GHZ": [(0,0,0),(1,1,1)], "EPR12": [(0,0,0),(1,1,0)], "EPR23": [(0,0,0),(0,1,1)],
     "PROD": [(0,0,0)]}
pairs = {"a": [("W","W"), ("GHZ","GHZ"), ("W","GHZ")], "b": [("EPR12","EPR23"), ("EPR12","W"), ("GHZ","EPR12")]}[pairset]
def tens(S, d=2):
    T = np.zeros((d,)*3, int)
    for c in S: T[c] = 1
    return T
cells2 = list(itertools.product(range(2), repeat=3)); cells4 = list(itertools.product(range(4), repeat=3))
GL2 = [np.array(m).reshape(2,2) for m in itertools.product(range(2), repeat=4) if (m[0]*m[3]-m[1]*m[2]) % 2]
pc = {}
def fast(S):
    k = tuple(sorted(S))
    if k not in pc: pc[k] = Hc(list(k), restarts=2, seed=len(k))[0]
    return pc[k]
def Hm2(S):
    T = tens(S); best = 9
    for g in itertools.product(GL2, repeat=3):
        U = np.einsum('ai,bj,ck,ijk->abc', *g, T) % 2; best = min(best, Hc([c for c in cells2 if U[c]], restarts=6, seed=1)[0])
    return best
def supp4(T, g): U = np.einsum('ai,bj,ck,ijk->abc', g[0], g[1], g[2], T) % 2; return [c for c in cells4 if U[c]]
def rand_gl4():
    while True:
        M = rng.integers(0, 2, (4, 4))
        if round(abs(np.linalg.det(M))) % 2: return M
ops = [(s, i, j) for s in range(3) for i in range(4) for j in range(4) if i != j]
res = []
for A, B in pairs:
    hA, hB = Hm2(F[A]), Hm2(F[B]); target = hA + hB
    TA, TB = tens(F[A]), tens(F[B]); T = np.einsum('ijk,lmn->iljmkn', TA, TB).reshape(4, 4, 4)
    best_val, best_S = 9, None; t0 = time.time(); starts = 0
    while time.time() - t0 < 240:
        g = [np.eye(4, dtype=int) for _ in range(3)] if starts == 0 else [rand_gl4() for _ in range(3)]
        starts += 1; cur = fast(supp4(T, g)); improved = True
        while improved and time.time() - t0 < 240:
            improved = False
            for s, i, j in rng.permutation(ops):
                g2 = [x.copy() for x in g]; g2[s][j] = (g2[s][j] + g2[s][i]) % 2
                v = fast(supp4(T, g2))
                if v < cur - 1e-6: g, cur, improved = g2, v, True; break
        if cur < best_val: best_val, best_S = cur, supp4(T, g)
    careful = Hc(best_S, restarts=10, seed=7)[0]
    res.append(dict(A=A, B=B, HmA=hA, HmB=hB, sum=target, best_found=careful, starts=starts, support_size=len(best_S)))
    print(f"{A} x {B}: Hm {hA:.4f} + {hB:.4f} = {target:.4f}; mixed-basis search best {careful:.4f} ({starts} starts, |S|={len(best_S)})"
          + ("  <-- BELOW SUM" if careful < target - 1e-3 else ""), flush=True)
json.dump(res, open(f"product_mix_{pairset}.json", "w"), default=float)
