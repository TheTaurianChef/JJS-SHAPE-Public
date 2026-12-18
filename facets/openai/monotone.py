"""Attack on property 1 (monotone under restriction) for the entropy-Crofton price, exhaustively over F_2.
Three sites at a unit equilateral triangle, each index 2-dimensional: tensors T in (F_2^2)^(x3), 256 of them.
Price of a SUPPORT S (set of cells (a,b,c)): Hc(S) = max_P sum_v w_v I(X_v ; X_rest), the Crofton integral for a triangle
(every cut isolates one vertex; w_v = total cut length isolating v, computed numerically).
 naive:  Hn(T) = Hc(supp T)                  (basis as given)
 minbas: Hm(T) = min over g in GL(2,F_2)^3 of Hc(supp(g.T))   (216 local bases; the classical fix)
Restriction: T' = (A1 x A2 x A3) T for ANY 2x2 matrices over F_2 (16^3 = 4096 maps, invertible or not).
Monotone means H(T') <= H(T) for all T and all maps. Report every violation (largest first)."""
import itertools, math, numpy as np
from scipy.optimize import minimize
tri = np.array([(0, 0), (1, 0), (0.5, math.sqrt(3) / 2)])
w = np.zeros(3)
n = 3600
for th in np.linspace(0, math.pi, n, endpoint=False):
    pr = tri @ np.array([math.cos(th), math.sin(th)]); o = np.argsort(pr)
    w[o[0]] += pr[o[1]] - pr[o[0]]; w[o[2]] += pr[o[2]] - pr[o[1]]
w *= 0.5 * math.pi / n
print("cut weights per vertex", np.round(w, 4), "(sum = half perimeter 1.5)")
cells = list(itertools.product(range(2), repeat=3))
def score(P, S):
    tot = 0.0
    for v in range(3):
        pv = np.zeros(2); pr = {}; 
        for p, c in zip(P, S):
            pv[c[v]] += p; r = tuple(c[k] for k in range(3) if k != v); pr[r] = pr.get(r, 0) + p
        h = lambda a: -sum(x * math.log2(x) for x in a if x > 1e-15)
        tot += w[v] * (h(pv) + h(pr.values()) - h(P))
    return tot
cache = {}
def Hc(S):
    S = tuple(sorted(S))
    if S in cache: return cache[S]
    if len(S) <= 1: cache[S] = 0.0; return 0.0
    best = 0.0
    rng = np.random.default_rng(len(S))
    for r in range(12):
        x0 = rng.normal(size=len(S)) if r else np.zeros(len(S))
        f = lambda x: -score(np.exp(x - x.max()) / np.exp(x - x.max()).sum(), S)
        res = minimize(f, x0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000})
        best = max(best, -res.fun)
    cache[S] = best; return best
def supp(T): return [c for c in cells if T[c]]
def apply(T, A):
    out = np.zeros((2, 2, 2), int)
    for c in cells:
        if T[c]:
            for d in cells:
                coef = A[0][d[0]][c[0]] * A[1][d[1]][c[1]] * A[2][d[2]][c[2]]
                out[d] = (out[d] + coef) % 2
    return out
mats = [np.array(m).reshape(2, 2) for m in itertools.product(range(2), repeat=4)]
GL = [m for m in mats if (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) % 2]
tensors = []
for bits in range(256):
    T = np.zeros((2, 2, 2), int)
    for k, c in enumerate(cells): T[c] = (bits >> k) & 1
    tensors.append(T)
key = lambda T: tuple(T.flatten())
for T in tensors: Hc(supp(T))
Hn = {key(T): Hc(supp(T)) for T in tensors}
Hm = {}
for T in tensors:
    Hm[key(T)] = min(Hc(supp(apply(T, g))) for g in itertools.product(GL, repeat=3))
print(f"{len(cache)} supports priced; GL(2,F2) has {len(GL)} elements")
for name, Hf in (("naive (given basis)", Hn), ("min over bases", Hm)):
    viol = []
    for T in tensors:
        for A in itertools.product(mats, repeat=3):
            T2 = apply(T, A); d = Hf[key(T2)] - Hf[key(T)]
            if d > 1e-6: viol.append((d, key(T), key(T2)))
    viol.sort(reverse=True)
    print(f"\n{name}: {len(viol)} violating (tensor, map) pairs out of {256*4096}")
    for d, a, b in viol[:3]:
        print(f"   +{d:.3f}: T = {a} (price {Hf[a]:.3f}) -> T' = {b} (price {Hf[b]:.3f})")
