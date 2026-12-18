"""Hand-proof support for Lemma E, two-cell diagonal case (2026-12-18). Region cells r, r' (diagonal) carry label j only; the
other cells sit at the other diagonal s1, s2. List every such T WITHOUT an antipodal pair and show j is never the lightest label."""
import itertools, numpy as np
exec(open("lemmaE_push.py").read().split("st = {")[0])
r, r2, s1, s2 = (0, 0), (1, 1), (0, 1), (1, 0)
for j in range(3):
    ka, kb = [a for a in range(3) if a != j]
    opts = [(x, s) for x in (ka, kb) for s in (s1, s2)]
    for k in range(16):
        other = [opts[i] for i in range(4) if (k >> i) & 1]
        S = [(j,) + r, (j,) + r2] + [(x,) + s for x, s in other]
        anti = any(all(p != q for p, q in zip(a, b)) for a, b in itertools.combinations(S, 2))
        if anti: continue
        h, P = Hc(S); wt = np.zeros(3)
        for i, c in enumerate(S): wt[c[0]] += P[i]
        print(f"j={j} other={other} Hc={h:.4f} weights={np.round(wt,3)} j lightest? {wt[j] <= wt.min() + 1e-6}")
print("--- check of the hand proof: for EVERY such T (antipodal or not), min over the three splits of Hc(U) vs Hc(T)")
def split(S, j):
    keep = [a for a in range(3) if a != j]; T = {c for c in S}; U = []
    for ai, a in enumerate(keep):
        for rr in itertools.product(range(2), range(2)):
            if (((a,) + rr) in T) != (((j,) + rr) in T): U.append((ai,) + rr)
    return U
worst = -9
for j in range(3):
    ka, kb = [a for a in range(3) if a != j]; opts = [(x, s) for x in (ka, kb) for s in (s1, s2)]
    for k in range(16):
        S = [(j,) + r, (j,) + r2] + [(opts[i][0],) + opts[i][1] for i in range(4) if (k >> i) & 1]
        hT = Hc(S)[0]; hs = [Hc(split(S, x))[0] if split(S, x) else 0.0 for x in range(3)]
        worst = max(worst, min(hs) - hT)
        if hs[j] > hT + 1e-6: print(f"  splitting j itself RAISES the price: j={j} S={S} Hc(T)={hT:.4f} Hc(U_j)={hs[j]:.4f}; best split {min(hs):.4f}")
print("max over all 48 configs of (best split - Hc(T)):", round(worst, 6))
