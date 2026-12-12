"""Rigorous (ball-arithmetic) certification that Weil's form is positive on a facet,
with a proved lower bound on its room.  Everything is computed from the primes
(explicit formula), with python-flint / Arb balls; no zeros are used.

Q_ij = pole(x_ij) + arch(x_ij) - log(pi) K(x_ij) + prime(x_ij),  x_ij = |x_i - x_j|
  K(s)     = int h(v) h(v+s) dv,   h(v) = cos^2(pi v/2w) cos(T v) on [-w,w]   (closed form)
  pole     = A B (e^{x/2} + e^{-x/2}),  A = int h e^{-v/2}, B = int h e^{v/2} (closed form)
  arch(x)  = (1/pi) int_0^inf hhat(r)^2 cos(x r) Re psi(1/4 + i r/2) dr        (Arb integral + proved tail)
  prime(x) = - sum_{n prime power} Lambda(n)/sqrt(n) (K(log n - x) + K(log n + x))
Certificate: Q - r G positive definite (all leading principal minors > 0, rigorously),
so every unit vector of the facet (in the Gram norm) has room >= r."""
import math, sys, json, time
import numpy as np
from flint import arb, acb, arb_mat, ctx
ctx.prec = 80

PI = arb.pi()

def coeffs(w, T):
    a = PI / w
    if T == 0:
        return [arb(0), a, -a], [arb(0.5), arb(0.25), arb(0.25)]
    return [T, -T, T + a, -(T + a), T - a, -(T - a)], [arb(.25)] * 2 + [arb(.125)] * 4

def negpair(T):
    # index pairs (j,k) with om_j = -om_k exactly (structurally), so q = 0
    return {(0, 0), (1, 2), (2, 1)} if T == 0 else {(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)}

def K_arb(s, w, T):
    T0 = (T == 0) if not isinstance(T, arb) else (T.mid() == 0 and T.rad() == 0)
    """exact autocorrelation of the tuned bump at |s| (ball s); zero for |s| >= 2w."""
    s = abs(s)
    two_w = 2 * w
    if s >= two_w:
        return arb(0)
    om, c = coeffs(w, T)
    tot = acb(0)
    hi = w - s; lo = -w
    E = [acb(0, o * s).exp() for o in om]
    zp = negpair(0 if T0 else 1)
    for j, (oj, cj) in enumerate(zip(om, c)):
        for k, (ok, ck) in enumerate(zip(om, c)):
            q = oj + ok
            if (j, k) in zp:
                I = acb(hi - lo)
            else:
                I = (acb(0, q * hi).exp() - acb(0, q * lo).exp()) / acb(0, q)
            tot += cj * ck * E[k] * I
    val = tot.real
    if not (s < two_w):           # ball straddles 2w: K is continuous and 0 beyond
        val = val.union(arb(0))
    return val

def AB_arb(w, T):
    om, c = coeffs(w, T); out = []
    for sg in (arb(-0.5), arb(0.5)):
        tot = acb(0)
        for o, cc in zip(om, c):
            q = acb(sg, o)
            tot += cc * ((q * w).exp() - (-q * w).exp()) / q
        out.append(tot.real)
    return out

def hhat(r, w, T):
    """transform of the tuned bump at real r (acb), via sinc: entire, safe on balls."""
    a = PI / w
    def h0(y):
        return w * ((y * w).sinc() + ((y + a) * w).sinc() / 2 + ((y - a) * w).sinc() / 2)
    if T == 0:
        return h0(r)
    return (h0(r + T) + h0(r - T)) / 2

def arch_arb(x, w, T):
    a = PI / w
    U = arb(400) / w                       # integrate r in [0, T + U], bound the rest
    top = T + U
    quarter = acb(0.25)
    def f(r, analytic):
        hr = hhat(r, w, T)
        ps = ((quarter + r * acb(0, 0.5)).digamma() + (quarter - r * acb(0, 0.5)).digamma()) / 2
        return hr * hr * (x * r).cos() * ps
    I = acb.integral(f, 0, top, rel_tol=2.0 ** -60, eval_limit=10 ** 7, depth_limit=4000)
    # tail r > T+U: |hhat| <= (4/3) a^2/u^3 (u = r - T >= U >= 2a), |Re psi| <= log r + 1 (lemma: 0 <= Re psi(1/4+ir/2) <= log r for r >= 10, Binet's second formula)
    tail = arb(16) / 9 * a ** 4 * ((top.log() + 1) / (5 * U ** 5) + 1 / (4 * U ** 5))
    return I.real / PI + arb(0, tail.upper()) / PI

def primepowers(M):
    M = int(M) + 2
    sv = np.ones(M, bool); sv[:2] = False
    for p in range(2, int(M ** .5) + 1):
        if sv[p]: sv[p * p::p] = False
    ps = np.nonzero(sv)[0]
    out = [(int(p), int(p)) for p in ps]
    for p in ps[ps <= int(M ** .5) + 1]:
        q = int(p) * int(p)
        while q < M:
            out.append((q, int(p))); q *= int(p)
    out.sort()
    return out

def build(xs, w, T):
    """xs: list of floats (exact dyadics); w, T: arb.  Returns Q, G as arb_mat."""
    n = len(xs); X = [arb(v) for v in sorted(xs)]
    span = sorted(xs)[-1] - sorted(xs)[0]
    pp = primepowers(math.exp(span + 2 * float(w.mid()) + 0.01) + 3)
    lnv = np.array([math.log(q) for q, _ in pp])
    A, B = AB_arb(w, T)
    cache = {}
    def entry(i, j):
        s = abs(X[i] - X[j]); key = round(float(abs(sorted(xs)[i] - sorted(xs)[j])), 12)
        if key in cache: return cache[key]
        Kx = K_arb(s, w, T)
        pole = A * B * ((s / 2).exp() + (-s / 2).exp())
        ar = arch_arb(s, w, T)
        lo = np.searchsorted(lnv, float(s.mid()) - 2 * float(w.mid()) - 1e-9)
        hi = np.searchsorted(lnv, float(s.mid()) + 2 * float(w.mid()) + 1e-9, 'right')
        pr = arb(0)
        for idx in range(lo, hi):
            q, p = pp[idx]
            lq = arb(q).log()
            pr += arb(p).log() / arb(q).sqrt() * K_arb(lq - s, w, T)
        if float(s.mid()) < 2 * float(w.mid()) + 1e-9:
            hi2 = np.searchsorted(lnv, 2 * float(w.mid()) - float(s.mid()) + 1e-9, 'right')
            for idx in range(0, hi2):
                q, p = pp[idx]
                pr += arb(p).log() / arb(q).sqrt() * K_arb(arb(q).log() + s, w, T)
        val = (pole + ar - PI.log() * Kx - pr, Kx)
        cache[key] = val; return val
    Q = arb_mat(n, n); G = arb_mat(n, n)
    for i in range(n):
        for j in range(n):
            q, g = entry(i, j); Q[i, j] = q; G[i, j] = g
    return Q, G

def certify(Q, G, r):
    n = Q.nrows(); M = Q - G * r
    for k in range(1, n + 1):
        sub = arb_mat([[M[i, j] for j in range(k)] for i in range(k)])
        if not (sub.det() > 0):
            return False
    return True

def float_room(Q, G):
    import scipy.linalg as la
    q = np.array([[float(Q[i, j].mid()) for j in range(Q.ncols())] for i in range(Q.nrows())])
    g = np.array([[float(G[i, j].mid()) for j in range(G.ncols())] for i in range(G.nrows())])
    return la.eigh(q, g, eigvals_only=True)[0]
