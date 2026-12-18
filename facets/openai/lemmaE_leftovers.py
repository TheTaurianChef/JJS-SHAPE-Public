"""The two leftovers (T bits 1187, 3025), 2026-12-18. Capacity bound: after a split, every site of U has 2 labels, so each cut's
mutual information is at most 1 bit and Hc(U) <= (1/2)(1 + 1 + 1) = 1.5 (equal cut weights). So Lemma E holds for ANY split of a
tensor T with Hc(T) >= 1.5. For both leftovers an explicit P on supp T (uniform, or a simple rational P) is evaluated EXACTLY
(rational arithmetic + logs) to show Hc(T) >= value(P) > 1.5. Also counts how many 3x2x2 tensors the capacity bound settles."""
import itertools, numpy as np, math, json
from fractions import Fraction as F
exec(open("lemmaE_push.py").read().split("st = {")[0])
cells3 = list(itertools.product(range(3), range(2), range(2)))
def exact_value(S, P):   # P: list of Fractions; returns float computed with exact masses
    def Hm(d): return -sum(float(q) * math.log2(float(q)) for q in d.values() if q > 0)
    tot = 0.0; HP = Hm({i: p for i, p in enumerate(P)})
    for v in range(3):
        a = {}; b = {}
        for c, p in zip(S, P):
            a[c[v]] = a.get(c[v], 0) + p; k = tuple(c[t] for t in range(3) if t != v); b[k] = b.get(k, 0) + p
        tot += 0.5 * (Hm(a) + Hm(b) - HP)
    return tot
res = {}
for bits in (1187, 3025):
    S = [c for k, c in enumerate(cells3) if (bits >> k) & 1]
    uni = [F(1, len(S))] * len(S); vu = exact_value(S, uni)
    res[bits] = {"cells": S, "uniform_value": vu, "Hc_numeric": Hc(S)[0]}
    print(bits, S, "uniform P value =", round(vu, 6), "> 1.5" if vu > 1.5 else "<= 1.5", "| Hc numeric", round(Hc(S)[0], 4))
n15 = 0
for bits in range(1, 2 ** 12):
    S = [c for k, c in enumerate(cells3) if (bits >> k) & 1]
    if Hc(S)[0] >= 1.5 - 1e-9: n15 += 1
print("tensors with Hc(T) >= 1.5 (Lemma E automatic for every split, equal weights):", n15, "of 4095")
res["n_capacity_settled"] = n15
json.dump(res, open("lemmaE_leftovers.json", "w"), default=str)
