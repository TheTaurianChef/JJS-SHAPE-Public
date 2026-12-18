"""Branch-and-bound version of the Q-certificate (2026-12-18). For a box B = {P on the simplex : lo <= P <= hi},
   max_{P in B} value(P) <= min_Q max_{P in B} sum_c P(c) f_Q(c),  f_Q(c) = sum_v w_v (-log2 Q_v(c_v)),
and the inner max over a box-and-simplex polytope is a greedy fill (exact). Boxes whose bound is below the target are discarded;
the rest are split on the widest coordinate. If every box is discarded, Hc(S) < target is PROVED (up to float64 rounding)."""
import itertools, numpy as np
from scipy.optimize import minimize
def greedy_max(coef, lo, hi):
    if lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12: return -np.inf    # empty box
    x = lo.copy(); rem = 1 - lo.sum(); val = float(coef @ lo)
    for k in np.argsort(-coef):
        add = min(hi[k] - lo[k], rem); val += coef[k] * add; rem -= add
        if rem <= 0: break
    return val
phi = lambda p: 0.0 if p <= 0 else -p * np.log2(p)
def phi_min(a, b): return min(phi(max(a, 0)), phi(min(b, 1)))
def phi_max(a, b): return phi(min(max(1 / np.e, a), b))
def grp_iv(S, lo, hi, key):
    g = {}
    for i, c in enumerate(S): k = key(c); a, b = g.get(k, (0, 0)); g[k] = (a + lo[i], b + hi[i])
    tl, th = lo.sum(), hi.sum()
    return {k: (max(a, 1 - (th - b)), min(b, 1 - (tl - a))) for k, (a, b) in g.items()}   # use sum = 1
def cond_lb(S, lo, hi, v):
    # H(X_v | X_-v) = H(X) - H(X_-v) >= LB H(X) - UB H(X_-v); also >= 0
    HX = sum(phi_min(*iv) for iv in grp_iv(S, lo, hi, lambda c: c).values())
    HR = sum(phi_max(*iv) for iv in grp_iv(S, lo, hi, lambda c: tuple(c[t] for t in range(len(c)) if t != v)).values())
    return max(0.0, HX - HR)
def box_bound(S, dims, w, lo, hi, x0=None):
    nv = len(dims); n = sum(dims); corr = sum(w[v] * cond_lb(S, lo, hi, v) for v in range(nv))
    def coef(x):
        Qs, k = [], 0
        for d in dims: z = x[k:k + d]; e = np.exp(z - z.max()); Qs.append(e / e.sum()); k += d
        return np.array([sum(-w[v] * np.log2(Qs[v][c[v]]) for v in range(nv)) for c in S])
    f = lambda x: greedy_max(coef(x), lo, hi)
    mid = (lo + hi) / 2; mid = mid / mid.sum(); xm = []
    for v, d in enumerate(dims):
        m = np.full(d, 1e-9)
        for i, c in enumerate(S): m[c[v]] += mid[i]
        xm.append(np.log(m / m.sum()))
    xm = np.concatenate(xm); bm = f(xm)
    if bm - corr < TARGET: return bm - corr, xm
    best = (bm, xm)
    for start in [xm] + ([x0] if x0 is not None else []):
        r = minimize(f, start, method="Nelder-Mead", options={"maxiter": 800, "xatol": 1e-7, "fatol": 1e-9})
        if r.fun < best[0]: best = (r.fun, r.x)
    return best[0] - corr, best[1]
TARGET = np.inf
def prove_below(S, dims, w, target, max_boxes=400000, verbose=True):
    global TARGET; TARGET = target
    n = len(S); stack = [(np.zeros(n), np.ones(n), None)]; done = 0; worst = -np.inf
    while stack:
        lo, hi, x0 = stack.pop()
        if lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12: done += 1; continue
        b, x = box_bound(S, dims, w, lo, hi, x0)
        if b < target: done += 1; worst = max(worst, b); continue
        k = int(np.argmax(hi - lo))
        if hi[k] - lo[k] < 1e-4: return False, done, ("stuck", lo, hi, b)
        mid = (lo[k] + hi[k]) / 2
        h1 = hi.copy(); h1[k] = mid; l2 = lo.copy(); l2[k] = mid
        stack.append((lo, h1, x)); stack.append((l2, hi, x))
        if done + len(stack) > max_boxes: return False, done, ("too many boxes",)
        if verbose and done % 2000 == 0 and done: print("  boxes closed", done, "open", len(stack), flush=True)
    return True, done, worst
