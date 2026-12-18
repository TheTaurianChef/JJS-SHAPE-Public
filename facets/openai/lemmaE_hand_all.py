"""Lemma E at 3x2x2 over F_2 (kernel e0+e1+e2): which tensors are closed by the simple hand arguments? (2026-12-18)
A1 capacity: antipodal pair in T (Hc(T) >= 1.5 >= Hc(U)).  A2 a label is absent: split it, U = T.
A3 T has a pair at Hamming distance >= 2 (Hc(T) >= 1) and some split empties a kept label (site 1 constant, Hc(U) <= 1)."""
import itertools, numpy as np, json
exec(open("lemmaE_push.py").read().split("st = {")[0])
cells = list(itertools.product(range(3), range(2), range(2)))
def split(S, j):
    keep = [a for a in range(3) if a != j]; T = set(S)
    return [(ai,) + rr for ai, a in enumerate(keep) for rr in itertools.product(range(2), range(2)) if (((a,) + rr) in T) != (((j,) + rr) in T)]
ham = lambda a, b: sum(x != y for x, y in zip(a, b))
left = []; stat = {"A1": 0, "A2": 0, "A3": 0, "rest": 0}
for bits in range(1, 4096):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]
    if any(ham(a, b) == 3 for a, b in itertools.combinations(S, 2)): stat["A1"] += 1; continue
    if len({c[0] for c in S}) < 3: stat["A2"] += 1; continue
    far = any(ham(a, b) >= 2 for a, b in itertools.combinations(S, 2))
    if far and any(len({c[0] for c in split(S, j)}) <= 1 for j in range(3)): stat["A3"] += 1; continue
    stat["rest"] += 1; left.append(S)
print(stat)
for S in left:
    hT = Hc(S)[0]; hs = [Hc(split(S, j))[0] if split(S, j) else 0 for j in range(3)]
    print(S, "Hc(T)=%.4f" % hT, "splits", [round(h, 4) for h in hs])
print("--- A4 check for the 28 left: rest-cells on one line (X2 or X3 constant across T)?",
      all(len({c[1] for c in S}) == 1 or len({c[2] for c in S}) == 1 for S in left))
# merge maps (kernel e_a + e_b): U = u (x) (T_a + T_b) + v (x) T_j, then min over the 6 target bases is automatic in Hm; here the
# basis (u, v): support of U is {0} x (T_a xor T_b) + {1} x T_j. Check Hc(U) <= Hc(T) for all T without an antipodal pair.
bad = 0; cnt = 0
for bits in range(1, 4096):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]; T = set(S)
    if any(ham(a, b) == 3 for a, b in itertools.combinations(S, 2)): continue
    hT = Hc(S)[0]
    for j in range(3):
        a, b = [x for x in range(3) if x != j]
        U = [(0,) + rr for rr in itertools.product(range(2), range(2)) if (((a,) + rr) in T) != (((b,) + rr) in T)] + \
            [(1,) + rr for rr in itertools.product(range(2), range(2)) if ((j,) + rr) in T]
        cnt += 1
        if U and Hc(U)[0] > hT + 1e-6: bad += 1
print("merge maps on non-antipodal T:", cnt, "checked,", bad, "raise the price (basis (u, v) only)")
