"""Fast numerical Hc for 3-site supports (equal weights 1/2), analytic gradient, softmax parametrisation (2026-12-18)."""
import numpy as np
from scipy.optimize import minimize
LN2 = np.log(2)
def _groups(S):
    S = np.asarray(S); out = []
    for v in range(3):
        a = np.unique(S[:, v], return_inverse=True)[1]
        rest = S[:, [t for t in range(3) if t != v]]
        b = np.unique(rest, axis=0, return_inverse=True)[1].ravel()
        out.append((a.ravel(), b))
    return out
def _val_grad(P, G, w):
    P = np.maximum(P, 1e-300); val = 0.0; g = np.zeros_like(P)
    HX = -(P * np.log2(P)).sum(); dHX = -(np.log2(P) + 1 / LN2)
    for v, (a, b) in enumerate(G):
        for idx in (a, b):
            m = np.bincount(idx, weights=P); mm = np.maximum(m, 1e-300)
            val += w[v] * -(m * np.log2(mm)).sum(); g += w[v] * -(np.log2(mm[idx]) + 1 / LN2)
        val -= w[v] * HX; g -= w[v] * dHX
    return val, g
def hc_fast(S, restarts=3, seed=0, w=(0.5, 0.5, 0.5)):
    S = list(S); n = len(S)
    if n <= 1: return 0.0, np.ones(n)
    G = _groups(S); rng = np.random.default_rng(seed); best = (-1.0, None)
    def f(x):
        e = np.exp(x - x.max()); P = e / e.sum(); v, g = _val_grad(P, G, w)
        gx = P * (g - (P * g).sum()); return -v, -gx
    for r in range(restarts):
        x0 = np.zeros(n) if r == 0 else rng.normal(scale=2.5, size=n)
        res = minimize(f, x0, jac=True, method="L-BFGS-B")
        if -res.fun > best[0]: e = np.exp(res.x - res.x.max()); best = (-res.fun, e / e.sum())
    return best
