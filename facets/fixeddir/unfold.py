"""Unfolded hearing test ("does the dough hold?", 2026-12-16, Jason Viera Sr.: "run the test").
Measure the off-line distance in units of the local mean zero gap: delta = u * 2 pi / log(T / 2 pi). At fixed u, does
the facets' hearing rate stay level as T rises (dough holds) or fall (the square-root wall again)?
Per height window: the moving weakest direction (best possible hearing, no provable bound), a fixed family of k = 16
(learned on half the heights, tested on the rest), that family's actual failure share, and its 2nd-moment union bound.
Usage: python3 unfold.py T_lo T_hi spacing heights   (REACHF env; deltas from fixeddir are not used)"""
import sys, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), '2']          # tiny import-time build; we rebuild below
import fixeddir as F
K0 = F.K0; H = Thi - Tlo; US = (0.1, 0.2, 0.3, 0.5, 1.0)
Ts = np.linspace(Tlo, Thi, NH); gap = 2 * math.pi / np.log(Ts / (2 * math.pi))
M0 = [F.form(T, 0) for T in Ts]; Ps = [F.Pd(T) for T in Ts]
Md = {u: [F.form(T, u * g) for T, g in zip(Ts, gap)] for u in US}
rng = np.random.default_rng(1); idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
vs = [nrm(la.eigh(M, K0)[1][:, 0]) for M in M0]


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


f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]
dd = np.full(len(fs), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
Wt = np.empty(len(f)); Wt[o] = 1 + 3 * math.pi / (H * dd)
fam = kmeans([vs[i] for i in tr], 16); fail = np.zeros(len(te), bool); union = 0.0
for v in fam:
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in M0]); p = np.array([qf(v, P) for P in Ps]); rho = (r - p).min()
    fail |= np.abs(p[te]) > rho
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    union += float(np.sum(Wt * np.abs(np.concatenate([F.WT * an, F.WT * bn]) / rho) ** 2))
mov = {u: float(np.mean([la.eigvalsh(Md[u][i], K0)[0] < 0 for i in te])) for u in US}
famh = {u: float(np.mean([min(qf(v, Md[u][i]) for v in fam) < 0 for i in te])) for u in US}
row = dict(T=[Tlo, Thi], gap=float(gap.mean()), n=F.n, reach=F.reach, moving=mov, family16=famh,
           fail16=float(fail.mean()), union16=union)
print(f"T {Tlo:6.0f}-{Thi:6.0f}  gap {gap.mean():.3f}  n {F.n:2d}  | moving " + " ".join(f"{mov[u]:.2f}" for u in US)
      + "  | family16 " + " ".join(f"{famh[u]:.2f}" for u in US) + f"  | fail {fail.mean():.2f}  union {union:.2f}", flush=True)
json.dump(row, open(f'unfold_{int(Tlo)}_{int(Thi)}_sp{sp}.json', 'w'))
