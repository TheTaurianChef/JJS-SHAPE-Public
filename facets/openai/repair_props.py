"""Re-check properties 1-2 for the REPAIRED price (bases from extension fields), using F_4 = F_2[w]/(w^2+w+1) (2026-12-18).
(a) Hm over F_4 of each 2x2x2 type, including the F_2 pencil with x^2+x+1 (no roots over F_2, splits over F_4): does any price drop
    when the field grows from F_2 to F_4? (If not, the repaired price equals the F_2 price on these, and earlier results carry over.)
(b) Lemma E over F_4 (property 1 in its reduced form): random 3x2x2 tensors with entries in F_4, random maps B: F_4^3 -> F_4^2 at
    site 0; is min over target bases h in GL(2,F_4) of Hc(supp hBT) <= Hc(supp T)?"""
import itertools, numpy as np, sys, json
sys.argv = ["x", "0.5,0.5,0.5", "0", "0"]
exec(open("product.py").read().split("cells = list")[0])
MUL = np.array([[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]])          # F_4: 0, 1, w=2, w^2=3; addition = XOR
def det2(m): return MUL[m[0,0], m[1,1]] ^ MUL[m[0,1], m[1,0]]
G4 = np.array([np.array(m).reshape(2, 2) for m in itertools.product(range(4), repeat=4) if det2(np.array(m).reshape(2, 2))])
# simple explicit transform for 2x2x2 over F_4, vectorized over a batch of g0
def transform(g0s, g1, g2, T):
    U = np.zeros((len(g0s), 2, 2, 2), dtype=int)
    for a, b, c in itertools.product(range(2), repeat=3):
        acc = np.zeros(len(g0s), dtype=int)
        for i, j, k in itertools.product(range(2), repeat=3):
            if T[i, j, k]: acc ^= MUL[MUL[g0s[:, a, i], MUL[g1[b, j], g2[c, k]]], T[i, j, k]]
        U[:, a, b, c] = acc
    return U
cells = list(itertools.product(range(2), repeat=3)); bitw = 1 << np.arange(8)
price = {0: 0.0}
for m in range(1, 256): price[m] = Hc([c for k, c in enumerate(cells) if (m >> k) & 1], restarts=10, seed=m)[0]
def Hm4(T):
    best = 9.0
    for g1 in G4:
        for g2 in G4:
            masks = ((transform(G4, g1, g2, T).reshape(len(G4), 8) != 0) * bitw).sum(1)
            best = min(best, min(price[int(x)] for x in set(masks.tolist())))
    return best
def tens(S):
    T = np.zeros((2, 2, 2), int)
    for c in S: T[c] = 1
    return T
reps = {"wire (EPR)": tens([(0,0,0),(1,1,0)]), "W": tens([(0,0,1),(0,1,0),(1,0,0)]), "GHZ": tens([(0,0,0),(1,1,1)]),
        # pencil I (x) e0 + C (x) e1 with C = companion of x^2+x+1: no roots over F_2, splits over F_4
        "pencil x^2+x+1": tens([(0,0,0),(1,1,0),(0,1,1),(1,0,1),(1,1,1)])}
res = {"a": {}}
for name, T in reps.items():
    h2 = min(price[int(((np.einsum('ai,bj,ck,ijk->abc', *g, T) % 2).reshape(8) != 0) @ bitw)]
             for g in itertools.product([m for m in G4 if m.max() <= 1 and det2(m) == 1], repeat=3))
    h4 = Hm4(T); res["a"][name] = (h2, h4)
    print(f"(a) {name:16s} Hm over F_2 = {h2:.4f}   over F_4 = {h4:.4f}" + ("   DROPS" if h4 < h2 - 1e-4 else ""), flush=True)
# (b) Lemma E over F_4
rng = np.random.default_rng(4); cells3 = list(itertools.product(range(3), range(2), range(2))); pc3 = {}
def price3(S):
    k = tuple(sorted(S))
    if k not in pc3: pc3[k] = Hc(list(k), restarts=8, seed=len(k))[0]
    return pc3[k]
viol = 0; pairs = 0
for t in range(300):
    T = np.where(rng.random((3, 2, 2)) < rng.uniform(0.3, 0.8), rng.integers(1, 4, (3, 2, 2)), 0)
    if not T.any(): continue
    h0 = price3([c for c in cells3 if T[c]])
    for _ in range(12):
        B = rng.integers(0, 4, (2, 3))
        BT = np.zeros((2, 2, 2), int)
        for a, j, k in itertools.product(range(2), range(2), range(2)):
            acc = 0
            for i in range(3): acc ^= MUL[B[a, i], T[i, j, k]]
            BT[a, j, k] = acc
        if not BT.any(): continue
        hb = min(price[int((((transform(G4[h:h+1], np.eye(2, dtype=int), np.eye(2, dtype=int), BT)[0]) != 0).reshape(8)) @ bitw)] for h in range(len(G4)))
        pairs += 1; viol += hb > h0 + 1e-5
    if (t + 1) % 100 == 0: print(f"(b) {t+1} tensors, {pairs} (T, B) pairs, {viol} violations", flush=True)
res["b"] = dict(pairs=pairs, violations=int(viol)); print("(b) DONE", res["b"])
json.dump(res, open("repair_props.json", "w"))
