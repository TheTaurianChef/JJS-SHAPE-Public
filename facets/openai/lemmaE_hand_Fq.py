"""Lemma E at 3x2x2 over F_q (2026-12-18). Split with kernel of full weight: U_u = T_a + alpha T_j, U_v = T_b + beta T_j
(alpha, beta nonzero). Cancellation now depends on coefficients, so bound each split by its NO-CANCELLATION support
Umax(j) = {u} x (supp T_a U supp T_j) + {v} x (supp T_b U supp T_j) (Hc monotone under inclusion). Cases A1, A2, A4 are
support-only and carry over. For the supports that over F_2 needed A3 (emptying a label), test whether some j has
Hc(Umax(j)) <= Hc(T)."""
import itertools, numpy as np
exec(open("lemmaE_push.py").read().split("st = {")[0])
cells = list(itertools.product(range(3), range(2), range(2))); rr4 = list(itertools.product(range(2), range(2)))
ham = lambda a, b: sum(x != y for x, y in zip(a, b))
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]
    return [(0,) + r for r in rr4 if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in rr4 if (b,) + r in T or (j,) + r in T]
need = []; ok = 0
for bits in range(1, 4096):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]
    if any(ham(a, b) == 3 for a, b in itertools.combinations(S, 2)): continue
    if len({c[0] for c in S}) < 3: continue
    if len({c[1] for c in S}) == 1 or len({c[2] for c in S}) == 1: continue
    hT = Hc(S)[0]; hs = [Hc(umax(S, j))[0] for j in range(3)]
    if min(hs) <= hT + 1e-6: ok += 1
    else: need.append((S, hT, hs))
print("supports needing A3 over F_2:", ok + len(need), "| closed over every F_q by Umax:", ok, "| not:", len(need))
for S, hT, hs in need[:10]: print(" ", S, "Hc(T)=%.4f" % hT, "Umax prices", [round(h, 4) for h in hs])
print("--- the 24, with the best j and its Umax")
for bits in range(1, 4096):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]
    if any(ham(a, b) == 3 for a, b in itertools.combinations(S, 2)) or len({c[0] for c in S}) < 3: continue
    if len({c[1] for c in S}) == 1 or len({c[2] for c in S}) == 1: continue
    hT = Hc(S)[0]; hs = [Hc(umax(S, j))[0] for j in range(3)]; j = int(np.argmin(hs))
    print(S, "Hc=%.4f" % hT, "j=%d" % j, "Umax", umax(S, j), "%.4f" % hs[j])
print("--- exact combinatorial check (no optimisation): every support with all 3 labels, no antipodal pair, rest not on a line has")
print("    two labels whose slices both sit at ONE and the same rest-cell (so the two slices are proportional over any field)")
cnt = good = 0
for bits in range(1, 4096):
    S = [c for k, c in enumerate(cells) if (bits >> k) & 1]
    if any(ham(a, b) == 3 for a, b in itertools.combinations(S, 2)) or len({c[0] for c in S}) < 3: continue
    if len({c[1] for c in S}) == 1 or len({c[2] for c in S}) == 1: continue
    cnt += 1; sl = [frozenset(c[1:] for c in S if c[0] == x) for x in range(3)]
    good += any(len(sl[a]) == 1 and sl[a] == sl[b] for a, b in itertools.combinations(range(3), 2))
print("   ", good, "of", cnt)
