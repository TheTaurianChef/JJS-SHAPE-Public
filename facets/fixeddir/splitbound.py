"""Split bound (2026-12-16, Jason Viera Sr.: "Run it! Lets make history!!"). Give each part of the prime sum the bound it
can afford: p = p_small (prime powers n <= Y) + p_large (n > Y). Member j fails only if |p_j/rho_j| > 1, which needs
|p_small| > theta or |p_large| > 1 - theta, so
   share_j <= MV(u_small^m) / theta^(2m)  +  MV(u_large) / (1 - theta)^2
(Montgomery-Vaughan on the m-th power of the short part: exact-ish when Y^m <~ window; plain mean square on the long part).
Minimise over cut Y = T^c (c = 0.25, 0.33, 0.5, 0.6, 0.75), m = 1..4 and theta; union over a family; score = heard on unseen
heights - bound.   Usage: REACHF=1.1 python3 splitbound.py T_lo T_hi spacing heights"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0; H = Thi - Tlo; RF = float(os.environ.get('REACHF', '1.10')); logT = math.log(Tlo)
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
vs = [nrm(la.eigh(M, K0)[1][:, 0]) for M in F.M0]
f0 = np.concatenate([F.LN, -F.LN]); L0 = np.concatenate([F.LN, F.LN])
THETA = np.linspace(0.05, 0.95, 91)

def merge(f, c):
    key = np.round(f / 1e-9).astype(np.int64); u, inv = np.unique(key, return_inverse=True)
    cc = np.zeros(len(u), complex); np.add.at(cc, inv, c); ff = np.zeros(len(u)); np.add.at(ff, inv, f)
    return ff / np.bincount(inv), cc
def mv(f, c):
    if len(f) == 0: return 0.0
    o = np.argsort(f); f, c = f[o], c[o]
    d = np.full(len(f), np.inf); d[1:] = np.minimum(d[1:], np.diff(f)); d[:-1] = np.minimum(d[:-1], np.diff(f))
    return float(np.sum(np.abs(c) ** 2 * (1 + 3 * math.pi / (H * d))))
def powmv(f, c, m):
    F_, C_ = f.copy(), c.copy()
    for _ in range(m - 1):
        if len(F_) * len(f) > 4e6: return None
        F_, C_ = merge((F_[:, None] + f[None, :]).ravel(), (C_[:, None] * c[None, :]).ravel())
    return mv(F_, C_)
def member(v):
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); rho = (r - p).min()
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    return np.concatenate([F.WT * an, F.WT * bn]) / rho, p / rho
def kmeans(V, k, iters=60):
    C = [V[j] for j in rng.choice(len(V), k, replace=False)]
    for _ in range(iters):
        lab = np.array([[abs(np.conj(c) @ K0 @ v) ** 2 for c in C] for v in V]).argmax(1); newC = []
        for j in range(k):
            S = [V[i] for i in range(len(V)) if lab[i] == j]
            if not S: newC.append(V[rng.integers(len(V))]); continue
            Pr = sum(np.outer(v, np.conj(v)) for v in S) / len(S)
            newC.append(nrm(la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]))
        C = newC
    return C
def split_table(u):
    """For each cut c and m: (small moment, large mean square). Plain whole-sum MV as c = None."""
    out = {'whole': mv(f0, u)}
    for c in (0.25, 0.33, 0.5, 0.6, 0.75):
        sm = L0 <= c * logT
        large = mv(f0[~sm], u[~sm])
        for m in (1, 2, 3, 4):
            s = powmv(f0[sm], u[sm], m)
            if s is not None: out[(c, m)] = (s, large)
    return out
def fam_bound(tabs):
    """Best total over the family: same cut and m for all members, theta per member (each minimised alone)."""
    best = (sum(t['whole'] for t in tabs), 'whole', None)
    keys = set.intersection(*[set(k for k in t if k != 'whole') for t in tabs])
    for key in keys:
        m = key[1]; tot = 0.0
        for t in tabs:
            s, l = t[key]; tot += float(np.min(s / THETA ** (2 * m) + l / (1 - THETA) ** 2))
        if tot < best[0]: best = (tot, key, None)
    return best
DS = (0.1, 0.2, 0.3)
mov = {d: float(np.mean([la.eigvalsh(F.Md[d][i], K0)[0] < 0 for i in te])) for d in DS}
print(f"T {Tlo:.0f}-{Thi:.0f} reach {F.reach:.2f} = {F.reach / logT:.2f} log T | moving hears {mov[0.1]:.2f}/{mov[0.2]:.2f}/{mov[0.3]:.2f}", flush=True)
row = dict(T=[Tlo, Thi], reach=F.reach, reach_over_logT=F.reach / logT, moving=mov, fam={})
for k in (1, 4, 16):
    fam = kmeans([vs[i] for i in tr], k); mem = [member(v) for v in fam]; tabs = [split_table(u) for u, _ in mem]
    whole = sum(t['whole'] for t in tabs); best, key, _ = fam_bound(tabs)
    truef = float(np.mean(np.any([np.abs(pr[te]) > 1 for _, pr in mem], axis=0)))
    heard = {d: float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in DS}
    # energy split at the best cut, for the record
    print(f"   family {k:2d}: heard {heard[0.1]:.2f}/{heard[0.2]:.2f}/{heard[0.3]:.2f}  true fail {truef:.2f}  "
          f"whole MV {whole:.3f} -> split {best:.3f} at {key}  score {heard[0.2]-best:+.2f} (0.2) / {heard[0.3]-best:+.2f} (0.3)", flush=True)
    if k == 1:
        t = tabs[0]
        print("      single direction, small-part moment / large-part mean square by cut:",
              "  ".join(f"c{c}: m1 {t[(c,1)][0]:.3f}+{t[(c,1)][1]:.3f}" + (f", m2 {t[(c,2)][0]:.4f}" if (c, 2) in t else "") for c in (0.25, 0.33, 0.5, 0.6, 0.75)), flush=True)
    row['fam'][k] = dict(heard=heard, true_fail=truef, whole=whole, split=best, key=str(key))
json.dump(row, open(f'splitbound_{int(Tlo)}_{RF}_sp{sp}.json', 'w'), indent=0)
