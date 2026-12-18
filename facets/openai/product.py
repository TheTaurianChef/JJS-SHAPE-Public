"""Property 2 test (2026-12-18): is the entropy-Crofton price additive in bits (= multiplicative) under tensor products?
Over a field, supp(A (x) B) = supp A x supp B, with site-v labels (a_v, b_v). Product P = P_A x P_B gives
Hc(S x T) >= Hc(S) + Hc(T) (MI adds for independent parts). The question is the other way: can a CORRELATED P on S x T beat it?
Pairs: all 2x2x2 supports (255) up to relabeling, random pairs; starts: product of optima + random restarts.
Usage: python3 product.py WEIGHTS NPAIRS SEED  (weights like 0.5,0.5,0.5)"""
import itertools, numpy as np, sys, json
from scipy.optimize import minimize
w = np.array([float(a) for a in sys.argv[1].split(",")]); npairs = int(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3]))
H = lambda p: -np.sum(p[p > 1e-300] * np.log2(p[p > 1e-300]))
def groups(S):
    n = len(S); G = []
    for v in range(3):
        a = {}; b = {}
        for i, c in enumerate(S):
            a.setdefault(c[v], []).append(i); b.setdefault(tuple(c[k] for k in range(3) if k != v), []).append(i)
        Ma = np.zeros((len(a), n)); Mb = np.zeros((len(b), n))
        for r, idx in enumerate(a.values()): Ma[r, idx] = 1
        for r, idx in enumerate(b.values()): Mb[r, idx] = 1
        G.append((Ma, Mb))
    return G
def val(G, P): return sum(w[v] * (H(Ma @ P) + H(Mb @ P) - H(P)) for v, (Ma, Mb) in enumerate(G))
def Hc(S, starts=(), restarts=8, seed=0):
    S = list(S); n = len(S); G = groups(S)
    if n <= 1: return 0.0, np.ones(n)
    f = lambda x: -val(G, np.exp(x - x.max()) / np.exp(x - x.max()).sum())
    r = np.random.default_rng(seed); best = (-1, None)
    xs = [np.zeros(n)] + list(starts) + [r.normal(scale=2.5, size=n) for _ in range(restarts)]
    for x0 in xs:
        res = minimize(f, x0, method="L-BFGS-B")
        if -res.fun > best[0]: e = np.exp(res.x - res.x.max()); best = (-res.fun, e / e.sum())
    return best
cells = list(itertools.product(range(2), repeat=3))
supports = [[c for k, c in enumerate(cells) if (m >> k) & 1] for m in range(1, 256)]
cache = {}
def price(m):
    if m not in cache: cache[m] = Hc(supports[m - 1], restarts=10, seed=m)
    return cache[m]
out = []; worst = 0.0
for t in range(npairs):
    ma, mb = (int(x) for x in rng.integers(1, 256, 2))
    S, T = supports[ma - 1], supports[mb - 1]; (ha, Pa), (hb, Pb) = price(ma), price(mb)
    ST = [tuple((s[v], u[v]) for v in range(3)) for s in S for u in T]
    prod_start = np.log(np.array([Pa[i] * Pb[k] for i in range(len(S)) for k in range(len(T))]) + 1e-12)
    hst, _ = Hc(ST, starts=[prod_start], restarts=6, seed=t)
    excess = hst - ha - hb; worst = max(worst, excess)
    out.append(dict(a=ma, b=mb, ha=ha, hb=hb, hab=hst, excess=excess))
    if (t + 1) % 25 == 0: print(t + 1, "pairs; max excess", round(worst, 5), "; excess > 1e-4 in", sum(o["excess"] > 1e-4 for o in out), flush=True)
out.sort(key=lambda o: -o["excess"])
print("DONE", len(out), "pairs; max excess", round(worst, 5), "; excess > 1e-4:", sum(o["excess"] > 1e-4 for o in out), "; deficit < -1e-4:", sum(o["excess"] < -1e-4 for o in out))
for o in out[:6]: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()})
json.dump(out, open(f"product_{sys.argv[3]}.json", "w"))
