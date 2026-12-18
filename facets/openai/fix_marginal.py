"""Fixed price (2026-12-18): value(P) = sum_v w_v H(X_v) (marginal entropies) instead of sum_v w_v I(X_v; X_-v). 3-site placements.
Checks: test values; Hm of A1, W exhaustive; product of best supports vs the sum (A1 (x) W, A1 (x) A2)."""
import itertools, numpy as np
from scipy.optimize import minimize
exec(open("hunt_p2c.py").read().split("w = (0.5, 0.5, 0.5); rng")[0])
def val_m(S, P, w):
    S = np.asarray(S); tot = 0.0
    for v in range(3):
        m = np.bincount(np.unique(S[:, v], return_inverse=True)[1].ravel(), weights=P); m = m[m > 0]; tot += w[v] * -(m * np.log2(m)).sum()
    return tot
def hm_cells(S, w, R=40, seed=0):
    S = list(S); n = len(S)
    if n <= 1: return 0.0
    rng = np.random.default_rng(seed); best = 0.0
    f = lambda x: -val_m(S, np.exp(x - x.max()) / np.exp(x - x.max()).sum(), w)
    for r in range(R):
        res = minimize(f, np.zeros(n) if r == 0 else rng.normal(scale=2.5, size=n), method="L-BFGS-B"); best = max(best, -res.fun)
    return best
def Hm_new(A, w):
    d = A.shape; Gs = [gl(n) for n in d]; cells = list(itertools.product(*[range(n) for n in d])); seen = set(); best = (9, None)
    for g1 in Gs[0]:
        for g2 in Gs[1]:
            for g3 in Gs[2]:
                U = np.einsum('ai,bj,ck,ijk->abc', g1, g2, g3, A) % 2; key = U.astype(bool).tobytes()
                if key in seen: continue
                seen.add(key); S = [c for c in cells if U[c]]; v = hm_cells(S, w, R=6)
                if v < best[0]: best = (v, S)
    return best[0], best[1]
w = (0.5, 0.5, 0.5)
print("test values (marginal version): EPR", round(hm_cells([(0,0,0),(1,1,0)], w), 4), "GHZ", round(hm_cells([(0,0,0),(1,1,1)], w), 4),
      "W", round(hm_cells([(0,0,1),(0,1,0),(1,0,0)], w), 4),
      "<2,2,2> matmul", round(hm_cells([((i,j),(j,k),(k,i)) for i in range(2) for j in range(2) for k in range(2)] and [(2*i+j, 2*j+k, 2*k+i) for i in range(2) for j in range(2) for k in range(2)], w), 4))
hA, SA = Hm_new(A1, w); hW, SW = Hm_new(W, w); hA2, SA2 = Hm_new(A2, w)
print("Hm_new(A1) %.4f  Hm_new(W) %.4f  Hm_new(A2) %.4f" % (hA, hW, hA2))
for name, S1, S2, t in [("A1xW", SA, SW, hA + hW), ("A1xA2", SA, SA2, hA + hA2)]:
    d2 = 2 if name == "A1xW" else 2
    SP = [(a[0] * (2 if name == 'A1xW' else 3) + b[0], a[1] * 2 + b[1], a[2] * 2 + b[2]) for a in S1 for b in S2]
    print(name, "product of best supports: %.6f vs sum %.6f" % (hm_cells(SP, w, R=60), t))
