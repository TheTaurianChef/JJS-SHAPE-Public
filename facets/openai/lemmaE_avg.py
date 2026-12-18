"""Lemma E test in the first case NOT covered by the data-processing proof: site 1 has dimension 3, sites 2, 3 dimension 2,
over F_2, equilateral triangle (cut weights 1/2 each). For every tensor T (4095 nonzero) and every map B: F_2^3 -> F_2^2 at
site 1 (64 maps): is min over target bases h in GL(2,F_2) of Hc(supp(h B T)) <= Hc(supp T)?  (Lemma E)
Hc(S) = max_P (1/2) sum_v I(X_v ; X_rest), maximized with L-BFGS over softmax weights, several restarts."""
import itertools, math, numpy as np, sys, json
from scipy.optimize import minimize
dims = (3, 2, 2); cells = list(itertools.product(*[range(d) for d in dims]))
w = np.array([0.5, 0.5, 0.5])
def make_score(S):
    S = list(S); n = len(S)
    groups = []
    for v in range(3):
        a = {}; b = {}
        for i, c in enumerate(S):
            a.setdefault(c[v], []).append(i); b.setdefault(tuple(c[k] for k in range(3) if k != v), []).append(i)
        Ma = np.zeros((len(a), n)); Mb = np.zeros((len(b), n))
        for r, idx in enumerate(a.values()): Ma[r, idx] = 1
        for r, idx in enumerate(b.values()): Mb[r, idx] = 1
        groups.append((Ma, Mb))
    def f(x):
        e = np.exp(x - x.max()); P = e / e.sum()
        h = lambda p: -np.sum(p[p > 1e-300] * np.log2(p[p > 1e-300]))
        HP = h(P); tot = 0.0
        for v, (Ma, Mb) in enumerate(groups): tot += w[v] * (h(Ma @ P) + h(Mb @ P) - HP)
        return -tot
    return f, n
cache = {}
def Hc(S):
    S = tuple(sorted(S))
    if S in cache: return cache[S]
    if len(S) <= 1: cache[S] = 0.0; return 0.0
    f, n = make_score(S); rng = np.random.default_rng(n); best = 0.0
    for r in range(8):
        x0 = np.zeros(n) if r == 0 else rng.normal(scale=2, size=n)
        res = minimize(f, x0, method="L-BFGS-B"); best = max(best, -res.fun)
    cache[S] = best; return best
def supp(T): return [c for c in itertools.product(*[range(d) for d in T.shape]) if T[c] % 2]
GL2 = [np.array(m).reshape(2, 2) for m in itertools.product(range(2), repeat=4) if (m[0]*m[3] - m[1]*m[2]) % 2]
Bs = [np.array(m).reshape(2, 3) for m in itertools.product(range(2), repeat=6)]
viol = []; viol_max = []; worst = 0.0; count = 0
for bits in range(1, 2 ** 12):
    T = np.zeros(dims, int)
    for k, c in enumerate(cells): T[c] = (bits >> k) & 1
    h0 = Hc(supp(T))
    for B in Bs:
        BT = np.einsum('ai,ijk->ajk', B, T) % 2
        if not BT.any(): continue
        vals = [Hc(supp(np.einsum("ai,ijk->ajk", h, BT) % 2)) for h in GL2]; hb = sum(vals) / len(vals); hx = max(vals)
        if hx - h0 > 1e-5: viol_max.append(1)
        count += 1
        if hb - h0 > 1e-5: viol.append((hb - h0, bits, B.flatten().tolist()))
    if bits % 512 == 0: print(f"  {bits}/4095 tensors, {count} pairs, {len(viol)} violations, {len(cache)} supports priced", flush=True)
viol.sort(reverse=True)
print(f"DONE: {count} (T, B) pairs; AVERAGE over target bases: {len(viol)} violations; MAX over target bases: {len(viol_max)} violations")
for d, b, B in viol[:5]: print(f"  +{d:.4f}: T bits {b}, B {B}")
json.dump({"pairs": count, "violations": viol[:50]}, open("lemmaE_avg.json", "w"))
