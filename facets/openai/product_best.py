"""Property 2, best bases (2026-12-18). product.py showed the plain price Hc is NOT additive: a factor whose support has a free
coordinate (e.g. e1 (x) (e0+e1) (x) e0, price 0) lets P copy the other factor's labels into it (excess up to 0.5-0.75 bits).
But Hm takes the min over bases, and there that factor collapses to one cell. Test: for 2x2x2 tensors over F_2, take each factor's
BEST basis support (argmin over GL(2,F_2)^3), price the product of the two best supports, compare with Hm(A) + Hm(B).
(Hc(best_A x best_B) >= Hm(A (x) B) always, so additivity here gives Hm(A (x) B) <= Hm(A) + Hm(B).)
Usage: python3 product_best.py WEIGHTS SEED NPAIRS"""
import itertools, numpy as np, sys, json
sys.argv = [sys.argv[0], sys.argv[1], "0", sys.argv[2], sys.argv[3]]
src = open("product.py").read().split("cells = list")[0]; exec(src)
seed, npairs = int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
cells = list(itertools.product(range(2), repeat=3))
GL2 = [np.array(m).reshape(2, 2) for m in itertools.product(range(2), repeat=4) if (m[0]*m[3] - m[1]*m[2]) % 2]
pcache = {}
def price_supp(S):
    k = tuple(sorted(S))
    if k not in pcache: pcache[k] = Hc(list(k), restarts=8, seed=len(k))
    return pcache[k]
best = {}
for m in range(1, 256):
    T = np.zeros((2, 2, 2), int)
    for k, c in enumerate(cells): T[c] = (m >> k) & 1
    bb = None
    for g0 in GL2:
        for g1 in GL2:
            for g2 in GL2:
                U = np.einsum('ai,bj,ck,ijk->abc', g0, g1, g2, T) % 2
                S = tuple(c for c in cells if U[c]); h = price_supp(S)[0]
                if bb is None or h < bb[0] - 1e-9 or (abs(h - bb[0]) < 1e-9 and len(S) < len(bb[1])): bb = (h, S)
    best[m] = bb
print("Hm values:", sorted({round(b[0], 4) for b in best.values()}), flush=True)
out = []; worst = -9
for t in range(npairs):
    ma, mb = (int(x) for x in rng.integers(1, 256, 2))
    (ha, S), (hb, T) = best[ma], best[mb]; Pa, Pb = price_supp(S)[1], price_supp(T)[1]
    ST = [tuple((s[v], u[v]) for v in range(3)) for s in S for u in T]
    start = np.log(np.array([Pa[i] * Pb[k] for i in range(len(S)) for k in range(len(T))]) + 1e-12)
    hst = Hc(ST, starts=[start], restarts=6, seed=t)[0]; ex = hst - ha - hb; worst = max(worst, ex)
    out.append(dict(a=ma, b=mb, Sa=[list(c) for c in S], Sb=[list(c) for c in T], ha=ha, hb=hb, hab=hst, excess=ex))
    if (t + 1) % 25 == 0: print(t + 1, "max excess", round(worst, 5), "; > 1e-4:", sum(o["excess"] > 1e-4 for o in out), flush=True)
out.sort(key=lambda o: -o["excess"])
print("DONE", len(out), "max excess", round(worst, 5), "; > 1e-4:", sum(o["excess"] > 1e-4 for o in out))
for o in out[:4]: print(o["Sa"], o["Sb"], round(o["ha"], 4), round(o["hb"], 4), round(o["hab"], 4))
json.dump(out, open(f"product_best_{seed}.json", "w"), default=float)
