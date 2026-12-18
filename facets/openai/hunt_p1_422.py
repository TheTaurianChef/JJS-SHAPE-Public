"""Counterexample hunt, property 1, over F_2 (2026-12-18). T: every support orbit of shape 4x2x2. B: every one-step map at site 1
(F_2^4 -> F_2^3), one per nonzero kernel vector (target basis is minimised over anyway). Hm(B T) = min over ALL bases
GL(3,2) x GL(2,2) x GL(2,2) (6,048) of Hc(support). Flag if Hm(B T) > Hc(supp T) (an upper bound for Hm(T)).
Prices: strong numerical Hc (restarts + all uniform 2-4 cell subsets); a price table over all 3x2x2 support orbits."""
import itertools, json, numpy as np, time
exec(open("lemmaE_push.py").read().split("st = {")[0])
from scipy.optimize import minimize
def Hc_strong(S, R=16, seed=1):
    n = len(S)
    if n <= 1: return 0.0
    best = Hc(S)[0]; rng = np.random.default_rng(seed)
    f = lambda x: -value(S, np.exp(x - x.max()) / np.exp(x - x.max()).sum())
    for r in range(R):
        res = minimize(f, rng.normal(scale=3, size=n), method="L-BFGS-B"); best = max(best, -res.fun)
    for m in (2, 3, 4):
        for sub in itertools.combinations(range(n), m):
            P = np.zeros(n); P[list(sub)] = 1 / m; best = max(best, value(S, P))
    return best
t0 = time.time()
# price table for 3x2x2 supports (by orbit)
c3 = list(itertools.product(range(3), range(2), range(2))); i3 = {c: k for k, c in enumerate(c3)}
G3 = [(p, q, r) for p in itertools.permutations(range(3)) for q in itertools.permutations(range(2)) for r in itertools.permutations(range(2))]
def canon3(m): return min(sum(1 << i3[(p[c[0]], q[c[1]], r[c[2]])] for c in c3 if (m >> i3[c]) & 1) for p, q, r in G3)
can3 = {}; price3 = {}
for m in range(1, 1 << 12):
    cm = canon3(m); can3[m] = cm
    if cm not in price3: price3[cm] = Hc_strong([c for c in c3 if (cm >> i3[c]) & 1])
print(len(price3), "3x2x2 orbits priced", round(time.time() - t0), "s", flush=True)
# bases
def gl(n): return [np.array(m).reshape(n, n) for m in itertools.product(range(2), repeat=n * n) if round(np.linalg.det(np.array(m).reshape(n, n))) % 2]
G3m = np.stack(gl(3)); G2m = gl(2); bitw = (1 << np.arange(12)).astype(np.int64)
def Hm_U(U):  # U: 3x2x2 int array over F_2
    best = 9.0
    for g2 in G2m:
        for g3 in G2m:
            V = np.einsum('nai,bj,ck,ijk->nabc', G3m, g2, g3, U) % 2
            for m in set(((V.reshape(len(G3m), 12) != 0) * bitw).sum(1).tolist()):
                if m: best = min(best, price3[can3[m]])
                else: best = min(best, 0.0)
    return best
# T orbits 4x2x2
c4 = list(itertools.product(range(4), range(2), range(2))); i4 = {c: k for k, c in enumerate(c4)}
G4 = [(p, q, r) for p in itertools.permutations(range(4)) for q in itertools.permutations(range(2)) for r in itertools.permutations(range(2))]
def canon4(m): return min(sum(1 << i4[(p[c[0]], q[c[1]], r[c[2]])] for c in c4 if (m >> i4[c]) & 1) for p, q, r in G4)
orbs = sorted({canon4(m) for m in range(1, 1 << 16)}); print(len(orbs), "4x2x2 orbits", round(time.time() - t0), "s", flush=True)
# one map per kernel vector: rows = a basis of the annihilator complement; B maps F^4 -> F^3 with kernel k
def B_for_kernel(k):
    k = np.array(k); rows = []
    for v in itertools.product(range(2), repeat=4):
        v = np.array(v)
        if v @ k % 2 == 0 and v.any():
            M = np.array(rows + [v])
            if np.linalg.matrix_rank(M) == len(M) and all(True for _ in [0]):
                # rank over F_2
                def rk2(A):
                    A = A.copy() % 2; r = 0
                    for c in range(A.shape[1]):
                        piv = [i for i in range(r, len(A)) if A[i, c]]
                        if not piv: continue
                        A[[r, piv[0]]] = A[[piv[0], r]]
                        for i in range(len(A)):
                            if i != r and A[i, c]: A[i] ^= A[r]
                        r += 1
                    return r
                if rk2(M) == len(M): rows.append(v)
        if len(rows) == 3: break
    return np.array(rows)
kernels = [k for k in itertools.product(range(2), repeat=4) if any(k)]; Bs = [(k, B_for_kernel(k)) for k in kernels]
flags = []; worst = -9; n = 0
for oi, m in enumerate(orbs):
    S = [c for c in c4 if (m >> i4[c]) & 1]; T = np.zeros((4, 2, 2), int)
    for c in S: T[c] = 1
    hT = Hc_strong(S)
    for k, B in Bs:
        U = np.einsum('ai,ijk->ajk', B, T) % 2; hU = Hm_U(U) if U.any() else 0.0
        n += 1; worst = max(worst, hU - hT)
        if hU > hT + 1e-6: flags.append(dict(S=S, kernel=list(k), HcT=hT, HmU=hU))
    if oi % 100 == 0: print(oi, "orbits,", n, "pairs,", len(flags), "flags, worst", round(worst, 4), round(time.time() - t0), "s", flush=True)
print("FINAL:", n, "(T, B) pairs;", len(flags), "flagged; max Hm(BT) - Hc(T) =", round(worst, 6))
json.dump(dict(pairs=n, flags=flags, worst=worst), open("hunt_p1_422.json", "w"))
