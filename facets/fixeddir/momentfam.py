"""Large sieve, second try: higher moments for the hearing family (2026-12-15, Jason Viera Sr.: "try the large sieve").
chainfam.py showed the family members are nearly independent (shared core ~0.02 vs ~0.4 each), so chaining cannot help.
For nearly independent polynomials the standard large-sieve move is a higher moment: member j fails iff |p_j/rho_j| > 1,
so share_j <= E|p_j/rho_j|^(2m), and E|p^m|^2 is the Montgomery-Vaughan mean value of the Dirichlet polynomial p^m
(frequencies = sums of m prime log-frequencies, coefficients convolved; length grows like N^m, so its MV weight grows).
(6th moment dropped: 664^3 frequency products do not fit in memory.) Union over the family: share <= sum_j MV(u_j^m). Also reports the ACTUAL exceedance on the 300 sampled heights
(max_j |p_j/rho_j|), which no bound can beat.  Usage: python3 momentfam.py T_lo T_hi spacing heights   (REACHF env)"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0; H = Thi - Tlo
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
vs = [nrm(la.eigh(F.M0[i], K0)[1][:, 0]) for i in range(NH)]
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
f0 = np.concatenate([F.LN, -F.LN])


def member(v):
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); pi = r - p; rho = pi.min()
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    return np.concatenate([F.WT * an, F.WT * bn]) / rho, p / rho


def mv(f, c, tol=1e-9):
    """MV bound sum |c|^2 (1 + 3 pi / (H d)) after merging equal frequencies."""
    o = np.argsort(f); f, c = f[o], c[o]
    key = np.round(f / tol).astype(np.int64); u, inv = np.unique(key, return_inverse=True)
    fc = np.zeros(len(u)); cc = np.zeros(len(u), complex); np.add.at(cc, inv, c); np.add.at(fc, inv, f)
    fc /= np.bincount(inv)
    d = np.full(len(fc), np.inf); d[1:] = np.minimum(d[1:], np.diff(fc)); d[:-1] = np.minimum(d[:-1], np.diff(fc))
    return float(np.sum(np.abs(cc) ** 2 * (1 + 3 * math.pi / (H * d))))


def power(f, c, m):
    F_, C_ = f.copy(), c.copy()
    for _ in range(m - 1):
        F_ = (F_[:, None] + f[None, :]).ravel(); C_ = (C_[:, None] * c[None, :]).ravel()
        key = np.round(F_ / 1e-9).astype(np.int64); u, inv = np.unique(key, return_inverse=True)   # merge as we go
        cc = np.zeros(len(u), complex); np.add.at(cc, inv, C_); ff = np.zeros(len(u)); np.add.at(ff, inv, F_)
        F_, C_ = ff / np.bincount(inv), cc
    return F_, C_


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


print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {F.n} bumps, spacing {sp}, reach {F.reach:.2f}, "
      f"{len(f0)} frequencies", flush=True)
print(f"  {'k':>3} {'m=1 (2nd)':>10} {'m=2 (4th)':>10}   actual worst |p/rho| | heard 0.2/0.3", flush=True)
out = []
for k in (1, 4, 16, 32):
    fam = kmeans([vs[i] for i in tr], k)
    mem = [member(v) for v in fam]
    sums = []
    for m in (1, 2):
        sums.append(sum(mv(*power(f0, u, m)) for u, _ in mem))
    worst = max(np.max(np.abs(pr)) for _, pr in mem)
    heard = [float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in (0.2, 0.3)]
    print(f"  {k:3d} {sums[0]:10.3f} {sums[1]:10.3f}   {worst:19.3f} | {heard[0]:.2f}/{heard[1]:.2f}", flush=True)
    out.append(dict(k=k, union_m=sums, worst_actual=worst, heard=heard))
tag = f"{int(Tlo)}_{int(Thi)}_sp{sp}_r{os.environ.get('REACHF', '1.10')}"
json.dump(dict(T=[Tlo, Thi], sp=sp, rows=out), open(f'momentfam_{tag}.json', 'w'), indent=1)
