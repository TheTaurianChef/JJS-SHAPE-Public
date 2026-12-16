"""Large sieve for the hearing family: pay for the family ONCE by chaining (2026-12-15, Jason Viera Sr.: "try the large sieve").
Setting as narrowfam.py (k fixed directions learned on half the heights, hearing tested on the unseen half).
Each member j fails at height T iff its prime pressure beats its non-prime room: |p_j(T)| > rho_j, with
p_j(T) = sum_n c_{j,n} e^(i f_n T) (frequencies +-log n). The Montgomery-Vaughan mean value is a weighted L2 norm,
E|p|^2 <= ||c||_w^2 = sum_n |c_n|^2 (1 + 3 pi/(H d_n)), so with u_j = c_j / rho_j:
  union bound:   share <= sum_j ||u_j||_w^2                        (option 3, pays k times)
  floor:         share >= max_j ||u_j||_w^2 for any bound of this kind (one member alone)
  chaining:      a tree over the members (recursive projective bisection); node vectors = weighted means of their
                 leaves. Along each root-to-leaf path |p_j| <= |p_root| + sum_levels |p_node - p_parent|; require level L's
                 increment <= theta_L for every node (sum theta_L = 1). Share <= sum_L S_L / theta_L^2 with
                 S_L = sum of ||u_node - u_parent||_w^2 over level L (root: ||u_root||^2); optimum theta_L ~ S_L^(1/3)
                 gives share <= (sum_L S_L^(1/3))^3.
Score = heard (unseen heights) - bound. Usage: python3 chainfam.py T_lo T_hi spacing heights   (REACHF env)"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0; n = F.n; deltas = F.deltas; H = Thi - Tlo
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
vs = [nrm(la.eigh(F.M0[i], K0)[1][:, 0]) for i in range(NH)]
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]
dd = np.full(len(fs), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
W = np.empty(len(f)); W[o] = 1 + 3 * math.pi / (H * dd)            # MV weights per frequency
wn = lambda u: float(np.sum(W * np.abs(u) ** 2))


def member(v):
    """Normalised coefficient vector u = c / rho for one fixed direction (rho = min non-prime room, as fixeddir.py)."""
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); rho = (r - p).min()
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    return np.concatenate([F.WT * an, F.WT * bn]) / rho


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


def chain_bound(U):
    """Recursive bisection tree over member vectors U (rows); returns (sum S^(1/3))^3 and the level sums."""
    levels = {}

    def rec(ids, parent, L):
        node = U[ids].mean(0)
        levels[L] = levels.get(L, 0.0) + wn(node - parent)
        if len(ids) == 1:
            return
        X = U[ids] - node; Xw = X * np.sqrt(W)
        _, _, Vh = np.linalg.svd(Xw, full_matrices=False); s = np.real(Xw @ np.conj(Vh[0]))
        left = ids[s <= np.median(s)]; right = ids[s > np.median(s)]
        if len(left) == 0 or len(right) == 0:
            left, right = ids[: len(ids) // 2], ids[len(ids) // 2:]
        rec(left, node, L + 1); rec(right, node, L + 1)
    rec(np.arange(len(U)), np.zeros(U.shape[1], complex), 0)
    S = np.array([levels[L] for L in sorted(levels)])
    return float(np.sum(S ** (1 / 3)) ** 3), S


print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, spacing {sp}, reach {F.reach:.2f}", flush=True)
print(f"  {'k':>3} {'union':>8} {'chain':>8} {'floor':>7}  heard@0.2 heard@0.3 | score 0.2/0.3: union, chain, floor", flush=True)
out = []
for k in (1, 2, 4, 8, 16, 32):
    fam = kmeans([vs[i] for i in tr], k)
    U = np.array([member(v) for v in fam])
    norms = [wn(u) for u in U]; union = sum(norms); floor = max(norms); chain, S = chain_bound(U)
    heard = {d: float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in (0.2, 0.3)}
    sc = lambda b: f"{heard[0.2] - b:+.2f}/{heard[0.3] - b:+.2f}"
    print(f"  {k:3d} {union:8.3f} {chain:8.3f} {floor:7.3f}  {heard[0.2]:9.2f} {heard[0.3]:9.2f} | "
          f"{sc(union)}, {sc(chain)}, {sc(floor)}   levels " + " ".join(f"{s:.3f}" for s in S), flush=True)
    out.append(dict(k=k, union=union, chain=chain, floor=floor, levels=S.tolist(), heard=heard))
tag = f"{int(Tlo)}_{int(Thi)}_sp{sp}_r{os.environ.get('REACHF', '1.10')}"
json.dump(dict(T=[Tlo, Thi], sp=sp, n=n, reach=F.reach, rows=out), open(f'chainfam_{tag}.json', 'w'), indent=1)
