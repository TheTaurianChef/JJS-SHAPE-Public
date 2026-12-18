"""Certified UPPER bounds for Hc on small supports (2026-12-18).
Since I(X_v; X_-v) = E[-log Q(X_v)] - H(X_v | X_-v) - D(P_v || Q) <= E[-log Q_v(X_v)] for ANY distribution Q_v on site v's labels,
   value(P) <= sum_v w_v E_P[-log2 Q_v(X_v)] <= max_{c in S} sum_v w_v (-log2 Q_v(c_v)) =: M(S; Q).
So Hc(S) <= min_Q M(S; Q). Any explicit Q is a certificate (checkable cell by cell). Tight iff some optimal P has every site
determined by the others and marginals Q."""
import itertools, numpy as np
from scipy.optimize import minimize
def M(S, Qs, w):
    return max(sum(-w[v] * np.log2(Qs[v][c[v]]) for v in range(len(w))) for c in S)
def ub(S, dims, w, restarts=6, seed=0):
    rng = np.random.default_rng(seed); n = sum(dims)
    def unpack(x):
        out, k = [], 0
        for d in dims:
            z = x[k:k + d]; e = np.exp(z - z.max()); out.append(e / e.sum()); k += d
        return out
    # epigraph: minimise t s.t. f_c(x) <= t (each f_c convex in logits)
    best = (np.inf, None)
    for r in range(restarts):
        x0 = np.concatenate([np.zeros(n) if r == 0 else rng.normal(size=n), [10.0]])
        cons = [{"type": "ineq", "fun": (lambda x, c=c: x[-1] - sum(-w[v] * np.log2(unpack(x[:-1])[v][c[v]]) for v in range(len(w))))} for c in S]
        res = minimize(lambda x: x[-1], x0, constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
        Qs = unpack(res.x[:-1]); val = M(S, Qs, w)        # re-evaluate the certificate directly
        if val < best[0]: best = (val, Qs)
    return best

# Two-sided certificate: I(X_v; X_-v) <= lam_v E[-log2 Q_v(X_v)] + (1 - lam_v) E[-log2 R_v(X_-v)] for any lam_v in [0,1] and any
# distributions Q_v (labels of site v) and R_v (tuples of the other sites), since I <= H(X_v) and I <= H(X_-v). Linear in P, so
#   Hc(S) <= max_{c in S} sum_v w_v [lam_v (-log2 Q_v(c_v)) + (1 - lam_v)(-log2 R_v(c_-v))].
def M2(S, lam, Qs, Rs, w):
    return max(sum(w[v] * (lam[v] * -np.log2(Qs[v][c[v]]) + (1 - lam[v]) * -np.log2(Rs[v][tuple(c[t] for t in range(len(w)) if t != v)]))
                   for v in range(len(w))) for c in S)
def ub2(S, dims, w, lams=(0.0, 0.25, 0.5, 0.75, 1.0), restarts=3, seed=0):
    rest = [sorted({tuple(c[t] for t in range(len(w)) if t != v) for c in S}) for v in range(len(w))]
    nq = [dims[v] for v in range(len(w))]; nr = [len(rest[v]) for v in range(len(w))]
    def unpack(x):
        Qs, Rs, k = [], [], 0
        for d in nq: z = x[k:k + d]; e = np.exp(z - z.max()); Qs.append(e / e.sum()); k += d
        for v, d in enumerate(nr): z = x[k:k + d]; e = np.exp(z - z.max()); Rs.append(dict(zip(rest[v], e / e.sum()))); k += d
        return Qs, Rs
    n = sum(nq) + sum(nr); rng = np.random.default_rng(seed); best = (np.inf, None)
    for lam in itertools.product(lams, repeat=len(w)):
        for r in range(restarts):
            x0 = np.concatenate([np.zeros(n) if r == 0 else rng.normal(size=n), [10.0]])
            f = lambda x, c: sum(w[v] * (lam[v] * -np.log2(unpack(x[:-1])[0][v][c[v]]) + (1 - lam[v]) * -np.log2(unpack(x[:-1])[1][v][tuple(c[t] for t in range(len(w)) if t != v)])) for v in range(len(w)))
            cons = [{"type": "ineq", "fun": (lambda x, c=c: x[-1] - f(x, c))} for c in S]
            res = minimize(lambda x: x[-1], x0, constraints=cons, method="SLSQP", options={"maxiter": 400, "ftol": 1e-12})
            Qs, Rs = unpack(res.x[:-1]); val = M2(S, lam, Qs, Rs, w)
            if val < best[0]: best = (val, (lam, Qs, Rs))
    return best
