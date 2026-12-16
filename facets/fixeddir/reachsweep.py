"""How short can the reach be and still hear, and does a higher moment then close the bound? (2026-12-16, Jason Viera Sr.:
"let's see if we can make history" -> "Yes" to the sweep). For one reach factor (REACHF env) and height window:
- hearing on UNSEEN heights at delta 0.1/0.2/0.3: moving weakest direction; fixed families of k = 1, 4, 16 (learned on the
  other half of heights, projective k-means as narrowfam.py)
- provable failure share for each family: P(|p_j/rho_j| > 1) <= E|p_j/rho_j|^(2m) <= MV(u_j^m) (Montgomery-Vaughan on the
  m-th power of the prime polynomial: a theorem for every m), summed over the family; take the best m in 1..4 that is
  computable (<= 4e6 frequency products). Short reach: p^m is short, MV is nearly exact, tails fall fast.
- true failure share (|p_j| > rho_j at some member) on unseen heights.
Score = heard - best provable bound.   Usage: REACHF=0.6 python3 reachsweep.py T_lo T_hi spacing heights"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F
K0 = F.K0; H = Thi - Tlo; RF = float(os.environ.get('REACHF', '1.10'))
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
nrm = lambda v: v / math.sqrt((np.conj(v) @ K0 @ v).real)
qf = lambda v, M: (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real
vs = [nrm(la.eigh(M, K0)[1][:, 0]) for M in F.M0]
f0 = np.concatenate([F.LN, -F.LN])

def merge(f, c):
    key = np.round(f / 1e-9).astype(np.int64); u, inv = np.unique(key, return_inverse=True)
    cc = np.zeros(len(u), complex); np.add.at(cc, inv, c); ff = np.zeros(len(u)); np.add.at(ff, inv, f)
    return ff / np.bincount(inv), cc

def mv(f, c):
    o = np.argsort(f); f, c = f[o], c[o]
    d = np.full(len(f), np.inf); d[1:] = np.minimum(d[1:], np.diff(f)); d[:-1] = np.minimum(d[:-1], np.diff(f))
    return float(np.sum(np.abs(c) ** 2 * (1 + 3 * math.pi / (H * d))))

def member(v):
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); rho = (r - p).min()
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    return np.concatenate([F.WT * an, F.WT * bn]) / rho, p / rho

def moments(u):
    out = {}; F_, C_ = f0.copy(), u.copy()
    for m in range(1, 5):
        if m > 1:
            if len(F_) * len(f0) > 4e6: break
            F_, C_ = merge((F_[:, None] + f0[None, :]).ravel(), (C_[:, None] * u[None, :]).ravel())
        out[m] = mv(F_, C_)
    return out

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

DS = (0.1, 0.2, 0.3)
mov = {d: float(np.mean([la.eigvalsh(F.Md[d][i], K0)[0] < 0 for i in te])) for d in DS}
row = dict(T=[Tlo, Thi], reach_factor=RF, reach=F.reach, reach_over_logT=round(F.reach / math.log(Tlo), 3), n=F.n,
           primes_to=round(math.exp(F.reach)), nfreq=len(f0), moving=mov, fam={})
print(f"T {Tlo:.0f}-{Thi:.0f} reach {F.reach:.2f} = {F.reach / math.log(Tlo):.2f} log T (primes to {math.exp(F.reach):.0f}, "
      f"{F.n} bumps) | moving hears {mov[0.1]:.2f}/{mov[0.2]:.2f}/{mov[0.3]:.2f}", flush=True)
for k in (1, 4, 16):
    fam = kmeans([vs[i] for i in tr], k)
    mem = [member(v) for v in fam]
    mom = [moments(u) for u, _ in mem]
    ms = sorted(set.intersection(*[set(x) for x in mom]))
    bounds = {m: sum(x[m] for x in mom) for m in ms}
    mbest = min(bounds, key=bounds.get); best = bounds[mbest]
    truef = float(np.mean(np.any([np.abs(pr[te]) > 1 for _, pr in mem], axis=0)))
    heard = {d: float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in DS}
    print(f"   family {k:2d}: heard {heard[0.1]:.2f}/{heard[0.2]:.2f}/{heard[0.3]:.2f}  true fail {truef:.2f}  bound by m: "
          + " ".join(f"m{m}={b:.3g}" for m, b in bounds.items()) + f"  -> score {heard[0.1]-best:+.2f}/{heard[0.2]-best:+.2f}/{heard[0.3]-best:+.2f}", flush=True)
    row['fam'][k] = dict(heard=heard, true_fail=truef, bounds=bounds, best_m=mbest, best=best)
json.dump(row, open(f'reachsweep_{int(Tlo)}_{RF}_sp{sp}.json', 'w'), indent=0)
