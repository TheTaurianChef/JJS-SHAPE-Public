"""Hearing gap, option 3: narrow the family (2026-12-15, Jason Viera Sr.: "let's run the hearing").
Between ONE fixed direction (provable, deaf: option 2) and the MOVING weakest direction (hears, no provable bound),
use a small family of k fixed directions. Learned on training heights: cluster the per-height weakest directions
(k-means on the projective unit sphere, |<u,v>|^2 similarity in the K0 metric), take each cluster's principal direction.
At a test height (unseen), the height is HEARD at delta if SOME family member's quadratic form goes negative with the
planted off-line quartet. Provable cost: each member needs its own Montgomery-Vaughan bound, so the failure share is at
most the SUM of the k members' MV shares (union bound). Score = heard share - summed MV share (positive = a provable
positive proportion of typical heights clear of such zeros).
Usage: python3 narrowfam.py T_lo T_hi spacing heights   (REACHF env as in fixeddir.py)"""
import sys, os, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp, NH = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
sys.argv = [sys.argv[0], str(Tlo), str(Thi), str(sp), str(NH)]
import fixeddir as F                      # builds the forms on NH heights in [Tlo, Thi]
K0 = F.K0; n = F.n; deltas = F.deltas; H = Thi - Tlo
rng = np.random.default_rng(1)
idx = rng.permutation(NH); tr, te = np.sort(idx[: NH // 2]), np.sort(idx[NH // 2:])
vs = [la.eigh(F.M0[i], K0)[1][:, 0] for i in range(NH)]
vs = [v / math.sqrt((np.conj(v) @ K0 @ v).real) for v in vs]


def qf(v, M):
    return (np.conj(v) @ M @ v).real / (np.conj(v) @ K0 @ v).real


def kmeans(V, k, iters=60):
    """Projective k-means: centres = top eigenvector of the cluster's K0-weighted projector."""
    C = [V[j] for j in rng.choice(len(V), k, replace=False)]
    for _ in range(iters):
        sim = np.array([[abs(np.conj(c) @ K0 @ v) ** 2 for c in C] for v in V]); lab = sim.argmax(1)
        newC = []
        for j in range(k):
            S = [V[i] for i in range(len(V)) if lab[i] == j]
            if not S:
                newC.append(V[rng.integers(len(V))]); continue
            Pr = sum(np.outer(v, np.conj(v)) for v in S) / len(S)
            u = la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]; newC.append(u / math.sqrt((np.conj(u) @ K0 @ u).real))
        C = newC
    return C


def mvshare(v):
    """Montgomery-Vaughan failure share for one fixed direction, as in fixeddir.py."""
    nv = (np.conj(v) @ K0 @ v).real
    r = np.array([qf(v, M) for M in F.M0]); p = np.array([qf(v, P) for P in F.Ps]); pi = r - p
    an = np.einsum('k,kln,l->n', np.conj(v), F.A, v) / nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v) / nv
    c = np.concatenate([F.WT * an, F.WT * bn]); f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]
    dd = np.full(len(fs), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
    return float(np.sum(np.abs(c[o]) ** 2 * (1 + 3 * math.pi / (H * dd))) / pi.min() ** 2), float(r.min())


print(f"T in [{Tlo:g},{Thi:g}], {NH} heights ({len(tr)} train / {len(te)} test), n = {n} bumps, spacing {sp}, "
      f"reach {F.reach:.2f}", flush=True)
print(f"  {'k':>3} {'MV sum':>8} {'min room':>9}   heard on TEST heights at delta = "
      + "  ".join(f"{d:4.2f}" for d in deltas) + "   | score at 0.2 / 0.3", flush=True)
out = []
for k in (1, 2, 4, 8, 16, 32):
    if k > len(tr):
        break
    fam = kmeans([vs[i] for i in tr], k)
    mv = [mvshare(v) for v in fam]; mvsum = sum(m for m, _ in mv); rmin = min(r for _, r in mv)
    heard = [float(np.mean([min(qf(v, F.Md[d][i]) for v in fam) < 0 for i in te])) for d in deltas]
    sc = {d: h - mvsum for d, h in zip(deltas, heard)}
    print(f"  {k:3d} {mvsum:8.3f} {rmin:9.3f}   " + "  ".join(f"{h:4.2f}" for h in heard)
          + f"   | {sc[0.2]:+.2f} / {sc[0.3]:+.2f}", flush=True)
    out.append(dict(k=k, mv_each=[m for m, _ in mv], mv_sum=mvsum, room_min=rmin, heard=dict(zip(map(str, deltas), heard))))
mov = [float(np.mean([la.eigvalsh(F.Md[d][i], K0)[0] < 0 for i in te])) for d in deltas]
print(f"  {'mov':>3} {'(none)':>8} {'':9}   " + "  ".join(f"{h:4.2f}" for h in mov), flush=True)
tag = f"{int(Tlo)}_{int(Thi)}_sp{sp}_r{os.environ.get('REACHF', '1.10')}"
json.dump(dict(T=[Tlo, Thi], sp=sp, n=n, reach=F.reach, rows=out, moving=mov), open(f'narrowfam_{tag}.json', 'w'), indent=1)
