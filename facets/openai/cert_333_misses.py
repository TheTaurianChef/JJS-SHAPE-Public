"""The 7 sampled 3x3x3 orbits the Q-certificate misses: collapse (constant-context merge) inside Umax, then re-certify (2026-12-18)."""
import json, itertools, numpy as np
exec(open("lemmaE_push.py").read().split("st = {")[0]); exec(open("cert_ub.py").read())
ms = []; [ms.extend(json.load(open(f"lemmaE_333_sample_{s}.json"))["misses"]) for s in (1, 2)]
def umax(S, j):
    T = set(S); a, b = [x for x in range(3) if x != j]; R = list(itertools.product(range(3), range(3)))
    return [(0,) + r for r in R if (a,) + r in T or (j,) + r in T] + [(1,) + r for r in R if (b,) + r in T or (j,) + r in T]
def collapse_all(U):
    U = sorted(set(U))
    while True:
        hit = None
        for v in range(3):
            labs = sorted({c[v] for c in U})
            for p, q in itertools.combinations(labs, 2):
                if len({tuple(c[t] for t in range(3) if t != v) for c in U if c[v] in (p, q)}) == 1: hit = (v, p, q); break
            if hit: break
        if not hit: return U
        v, p, q = hit; U = sorted({tuple(p if (t == v and c[t] == q) else c[t] for t in range(3)) for c in U})
for m in ms:
    S = [tuple(c) for c in m["S"]]; best = 9
    for j in range(3):
        U = collapse_all(umax(S, j)); dims = tuple(max(c[v] for c in U) + 1 for v in range(3))
        u, _ = ub(U, dims, [0.5] * 3, restarts=4); 
        if u < best: best = u
    print("LB %.4f  best UB after collapse %.4f  -> %s" % (m["LB"], best, "closed" if best < m["LB"] - 1e-9 else "OPEN"))
    if best >= m["LB"] - 1e-9:
        for j in range(3):
            U = collapse_all(umax(S, j)); dims = tuple(max(c[v] for c in U) + 1 for v in range(3))
            u2, cert = ub2(U, dims, [0.5] * 3, lams=(0.0, 0.5, 1.0), restarts=1)
            print("   two-sided certificate, j=%d: %.4f (true Hc %.4f)" % (j, u2, Hc(U)[0]), flush=True)
