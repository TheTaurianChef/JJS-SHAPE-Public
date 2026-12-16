"""How often does the hearing family ACTUALLY fail? (2026-12-15, companion to chainfam.py / momentfam.py)
For each family (k members, learned on training heights), on the unseen test heights: share where SOME member's prime
pressure beats its minimum non-prime room (|p_j| > rho_j, the event every MV-type bound must cover), and share where
it beats the room at that height (|p_j(T)| > pi_j(T)). Score_true = heard - actual failure share: the best any
bound of this kind could ever give.  Usage: python3 truefail.py T_lo T_hi spacing heights"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
vs = [nrm(la.eigh(F.M0[i], K0)[1][:, 0]) for i in range(NH)]
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real


def kmeans(V, k, iters=60):
    C = [V[j] for j in rng.choice(len(V), k, replace=False)]
    for _ in range(iters):
        lab = np.array([[abs(np.conj(c) @ K0 @ v) ** 2 for c in C] for v in V]).argmax(1); newC = []
        for j in range(k):
            S = [V[i] for i in range(len(V)) if lab[i] == j]
            if not S:
                newC.append(V[rng.integers(len(V))]); continue
            Pr = sum(np.outer(v, np.conj(v)) for v in S) / len(S)
            newC.append(nrm(la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]))
        C = newC
    return C


print(f"T in [{Tlo:g},{Thi:g}], spacing {sp}, n = {F.n}; test heights only", flush=True)
print(f"  {'k':>3}  fail(|p|>rho_min)  fail(|p|>pi(T))  heard 0.2/0.3   true score 0.2/0.3 (vs rho_min)", flush=True)
out = []
for k in (1, 2, 4, 8, 16, 32):
    fam = kmeans([vs[i] for i in tr], k)
    fa = np.zeros(len(te), bool); fb = np.zeros(len(te), bool)
    for v in fam:
        r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); pi = r - p; rho = pi.min()
        fa |= np.abs(p[te]) > rho; fb |= np.abs(p[te]) > pi[te]
    heard = [float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in (0.2, 0.3)]
    print(f"  {k:3d}  {fa.mean():17.2f}  {fb.mean():15.2f}  {heard[0]:.2f}/{heard[1]:.2f}        "
          f"{heard[0]-fa.mean():+.2f}/{heard[1]-fa.mean():+.2f}", flush=True)
    out.append(dict(k=k, fail_rho=float(fa.mean()), fail_pi=float(fb.mean()), heard=heard))
json.dump(out, open(f'truefail_{int(Tlo)}_{int(Thi)}_sp{sp}.json', 'w'), indent=1)
