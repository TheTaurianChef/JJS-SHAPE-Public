"""Spot check (2026-12-18): Lemma E at 3x2x2 over F_3 with UNEQUAL cut weights. Random T (entries in F_3), random full-weight-kernel
maps B: F_3^3 -> F_3^2; Hm(U) = min over all 48 target bases in GL(2,3); compare with Hc(supp T)."""
import itertools, numpy as np, sys
src = open("lemmaE_push.py").read().split("st = {")[0]
res = {}
for W in ([0.9, 0.3, 0.6], [0.2, 1.0, 0.45], [1.0, 0.1, 0.1]):
    exec(src.replace("w = np.array([0.5, 0.5, 0.5])", f"w = np.array({W})"))
    G2 = [np.array(m).reshape(2, 2) for m in itertools.product(range(3), repeat=4) if round(np.linalg.det(np.array(m).reshape(2, 2))) % 3]
    rng = np.random.default_rng(7); viol = 0; n = 0; worst = -9
    for t in range(120):
        T = rng.integers(0, 3, size=(3, 2, 2)) * (rng.random((3, 2, 2)) < 0.5)
        if not T.any(): continue
        S = [c for c in itertools.product(range(3), range(2), range(2)) if T[c] % 3]; hT = Hc(S)[0]
        for m in range(4):
            while True:
                B = rng.integers(0, 3, size=(2, 3))
                if round(np.linalg.det(B[:, :2])) % 3 == 0 and round(np.linalg.det(B[:, 1:])) % 3 == 0: continue
                if all(round(np.linalg.det(B[:, [i, k]])) % 3 for i, k in ((0, 1), (0, 2), (1, 2))): break
            hU = 9
            for g in G2:
                U = np.einsum('ya,ab,brs->yrs', g, B, T) % 3
                SU = [c for c in itertools.product(range(2), range(2), range(2)) if U[c]]
                hU = min(hU, Hc(SU)[0] if SU else 0.0)
            n += 1; worst = max(worst, hU - hT); viol += hU > hT + 1e-6
    print(f"weights {W}: {n} (T, B) pairs, violations {viol}, max Hm(U) - Hc(T) = {worst:.4f}", flush=True)
