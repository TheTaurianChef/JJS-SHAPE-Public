"""Split case of Lemma E, rule test (2026-12-18). 3x2x2 over F_2, equilateral (cut weights 1/2).
Split maps: B: F_2^3 -> F_2^2 whose three columns are the three distinct nonzero vectors (6 maps). Up to relabeling, a target
basis is fixed by WHICH site-1 label j splits (its image is the sum of the two basis vectors; the other two labels become the basis).
Rule tested: split the label with the LEAST weight under an optimal P for T (P* = argmax of Hc on supp T).
Also reports: is the bound met by every choice of j? by the best j (Hm)? by the heaviest-split choice (control)?"""
import itertools, numpy as np, json
from scipy.optimize import minimize
import sys
w = np.array([float(a) for a in sys.argv[1].split(",")])
def make_score(S):
    S = list(S); n = len(S); groups = []
    for v in range(3):
        a = {}; b = {}
        for i, c in enumerate(S):
            a.setdefault(c[v], []).append(i); b.setdefault(tuple(c[k] for k in range(3) if k != v), []).append(i)
        Ma = np.zeros((len(a), n)); Mb = np.zeros((len(b), n))
        for r, idx in enumerate(a.values()): Ma[r, idx] = 1
        for r, idx in enumerate(b.values()): Mb[r, idx] = 1
        groups.append((Ma, Mb))
    h = lambda p: -np.sum(p[p > 1e-300] * np.log2(p[p > 1e-300]))
    def f(x):
        e = np.exp(x - x.max()); P = e / e.sum(); HP = h(P)
        return -sum(w[v] * (h(Ma @ P) + h(Mb @ P) - HP) for v, (Ma, Mb) in enumerate(groups))
    return f, n
cache = {}
def Hc(S):
    S = tuple(sorted(S))
    if S in cache: return cache[S]
    if len(S) <= 1: cache[S] = (0.0, np.ones(len(S))); return cache[S]
    f, n = make_score(S); rng = np.random.default_rng(n); best = (-1.0, None)
    for r in range(10):
        x0 = np.zeros(n) if r == 0 else rng.normal(scale=2, size=n)
        res = minimize(f, x0, method="L-BFGS-B")
        if -res.fun > best[0]:
            e = np.exp(res.x - res.x.max()); best = (-res.fun, e / e.sum())
    cache[S] = best; return best
def supp(T): return [c for c in itertools.product(*[range(d) for d in T.shape]) if T[c] % 2]
cols = [(1, 0), (0, 1), (1, 1)]
stats = {"pairs": 0, "light_viol": 0, "heavy_viol": 0, "any_j_viol": 0, "all_j_ok": 0, "best_viol": 0, "light_is_best": 0, "ties": 0}
bad_light = []
for bits in range(1, 2 ** 12):
    T = np.zeros((3, 2, 2), int)
    for k, c in enumerate(itertools.product(range(3), range(2), range(2))): T[c] = (bits >> k) & 1
    S = supp(T); h0, P = Hc(S)
    wt = np.zeros(3)
    for i, c in enumerate(S): wt[c[0]] += P[i]
    for j in range(3):                       # label j splits; others -> basis vectors
        pass
    # the 6 maps differ only by which label gets (1,1) and the order of the basis: price depends only on the split label j
    prices = []
    for j in range(3):
        others = [i for i in range(3) if i != j]
        B = np.zeros((2, 3), int); B[0, others[0]] = 1; B[1, others[1]] = 1; B[:, j] = 1
        BT = np.einsum('ai,ijk->ajk', B, T) % 2
        prices.append(Hc(supp(BT))[0] if BT.any() else 0.0)
    prices = np.array(prices); stats["pairs"] += 1
    order = np.argsort(wt); jl, jh = order[0], order[-1]
    if abs(wt[order[0]] - wt[order[1]]) < 1e-4: stats["ties"] += 1
    ok = prices <= h0 + 1e-5
    stats["all_j_ok"] += int(ok.all()); stats["any_j_viol"] += int(not ok.all()); stats["best_viol"] += int(not ok.any())
    # with ties, the rule may pick any of the tied-lightest labels: count a violation only if ALL tied-lightest fail
    light = [j for j in range(3) if wt[j] <= wt[jl] + 1e-4]
    if not any(ok[j] for j in light):
        stats["light_viol"] += 1; bad_light.append((float(max(prices[light].min() - h0, 0)), bits, wt.round(4).tolist(), prices.round(4).tolist(), round(h0, 4)))
    if not ok[jh]: stats["heavy_viol"] += 1
    if prices[jl] <= prices.min() + 1e-5: stats["light_is_best"] += 1
    if bits % 1024 == 0: print(bits, stats, flush=True)
bad_light.sort(reverse=True)
print("DONE", stats)
for b in bad_light[:8]: print("  light-rule fails:", b)
json.dump({"stats": stats, "light_rule_failures": bad_light[:100]}, open("lemmaE_rule_" + sys.argv[2] + ".json", "w"))
