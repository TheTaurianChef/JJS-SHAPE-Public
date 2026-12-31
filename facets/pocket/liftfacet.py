"""Lift the twin facet (31 Dec 2026). See notes/2026-12-31-lift.md.
Flat: D = H - F (H[a,b] = 1{ab+2 prime}, F = conditioned Hardy-Littlewood forecast).
(a) algebraic lifts: eigenvalues of D(x)D are products -> check the signal/edge ratio is unchanged.
(b) second floor: trace((H - tF)^4) = weighted count of closed 4-loops; compare with random R ~ Bernoulli(F)."""
import numpy as np, json, time, sys
C2 = 0.6601618
def primes(L):
    s = np.ones(L + 1, bool); s[:2] = False
    for i in range(2, int(L ** .5) + 1):
        if s[i]: s[i * i::i] = False
    return np.flatnonzero(s)
def build(x):
    lo = int(np.sqrt(x) / 2); hi = int(2 * np.sqrt(x)); bp = primes(hi + 2)
    P = bp[(bp >= lo) & (bp <= hi)]; n = len(P)
    Nn = P[:, None].astype(np.int64) * P[None, :]; M = (Nn + 2).ravel()
    order = np.argsort(M); Ms = M[order]; isp = np.zeros(len(M), bool); seg = 10 ** 7
    for a0 in range(int(Ms[0]), int(Ms[-1]) + 1, seg):
        b0 = min(a0 + seg, int(Ms[-1]) + 1); i0, i1 = np.searchsorted(Ms, a0), np.searchsorted(Ms, b0)
        if i1 == i0: continue
        s = np.ones(b0 - a0, bool)
        for p in bp:
            if p * p >= b0: break
            st = max(p * p, ((a0 + p - 1) // p) * p); s[st - a0::p] = False
        isp[order[i0:i1]] = s[Ms[i0:i1] - a0]
    H = isp.reshape(n, n).astype(float)
    small = [p for p in bp if 3 <= p <= 50]; head = np.prod([p * (p - 2) / (p - 1) ** 2 for p in small])
    cond = np.full(Nn.shape, 2 * C2 / head)
    for p in small: cond *= np.where((Nn + 2) % p == 0, 0.0, p / (p - 1))
    A = P[:, None].astype(float); B = P[None, :].astype(float)
    F = cond * ((A - 1) / (A - 2)) * ((B - 1) / (B - 2)) / np.log(Nn + 2.0)
    return P, H, F
def stats(X, Fref):
    e = np.linalg.eigvalsh(X - Fref)
    return dict(top=float(np.max(np.abs(e))), edges=float((X - Fref).sum()), t4=float(np.sum(e ** 4)), e=e)
out = {}
for x in [float(v) for v in sys.argv[1:]] or [4e6, 4e7]:
    t0 = time.time(); P, H, F = build(int(x)); n = len(P)
    rng = np.random.default_rng(11); pr = np.clip(F, 0, 1); null = []
    for k in range(40):
        R = (rng.random(F.shape) < pr).astype(float); R = np.triu(R) + np.triu(R, 1).T
        null.append(stats(R, F))
    def z(key, v):
        arr = np.array([d[key] for d in null]); return float((v - arr.mean()) / arr.std())
    edge = np.mean([d["top"] for d in null]) + 3 * np.std([d["top"] for d in null])
    row = dict(primes=n, entries=n * n, mean_F=float(F.mean()), arm_edge=float(edge))
    for name, t in [("real", 1.0), ("tip3", 0.97), ("tip10", 0.90), ("tip57", 0.43)]:
        s = stats(H, t * F)
        row[name] = dict(arm_pull=max(0.0, s["top"] - edge), edge_count_z=z("edges", s["edges"]), lift_t4_z=z("t4", s["t4"]))
    # (a) algebraic lift check: top |eig| of D(x)D over the null's (edge)^2
    e = stats(H, 0.9 * F)["e"]; tops = np.sort(np.abs(e))[::-1]
    row["algebraic_lift"] = dict(flat_ratio=float(tops[0] / edge), tensor_ratio=float(tops[0] ** 2 / edge ** 2),
                                 exterior_top=float(tops[0] * tops[1]), note="eigs of D(x)D are lambda_i*lambda_j: ratio is just squared, same verdict")
    row["seconds"] = round(time.time() - t0)
    out[str(int(x))] = row; print(json.dumps({str(int(x)): row}, indent=1), flush=True)
json.dump(out, open("experiments/liftfacet.json", "w"), indent=1)
