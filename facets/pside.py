"""Prime-side Weil form on one facet (no zeros used).

A facet is n bumps at log-positions x_k, each
    f_k(u) = cos^2(pi (u - x_k) / 2w) * cos(T (u - x_k))   for |u - x_k| <= w.
Q_ij = pole + arch(x) - log(pi) K(x) + prime(x),  x = |x_i - x_j|,
the same explicit formula as weil/fixedw.py, but with the bump autocorrelation K
in closed form, so it stays exact at any height T.  Room = smallest eigenvalue
of Q against the Gram matrix G."""
import math
import numpy as np
import scipy.linalg as la

EG = 0.5772156649015329


def coeffs(w, T):
    a = np.pi / w
    if T == 0:
        return np.array([0.0, a, -a]), np.array([.5, .25, .25])
    om = np.array([T, -T, T + a, -(T + a), T - a, -(T - a)])
    return om, np.array([.25, .25, .125, .125, .125, .125])


def K(s, w, T):
    """Autocorrelation of the tuned bump, exact (sum of exponentials)."""
    s = np.abs(np.atleast_1d(np.asarray(s, float)))
    om, c = coeffs(w, T)
    out = np.zeros(s.shape)
    m = s < 2 * w
    ss = s[m]
    lo, hi = -w, w - ss
    tot = np.zeros(ss.shape, complex)
    for oj, cj in zip(om, c):
        for ok, ck in zip(om, c):
            q = oj + ok
            I = (hi - lo) if abs(q) < 1e-12 else (np.exp(1j * q * hi) - np.exp(1j * q * lo)) / (1j * q)
            tot += cj * ck * np.exp(1j * ok * ss) * I
    out[m] = tot.real
    return out


def AB(w, T):
    om, c = coeffs(w, T)
    r = []
    for sg in (-.5, .5):
        q = 1j * om + sg
        r.append(np.real(np.sum(c * (np.exp(q * w) - np.exp(-q * w)) / q)))
    return r


_PP = None


def primepowers(M):
    """log n and Lambda(n)/sqrt(n) for prime powers n <= M (cached)."""
    global _PP
    if _PP is not None and _PP[0] >= M:
        return _PP[1], _PP[2]
    M = int(M) + 2
    sv = np.ones(M, bool)
    sv[:2] = False
    for p in range(2, int(M ** .5) + 1):
        if sv[p]:
            sv[p * p::p] = False
    ps = np.nonzero(sv)[0].astype(np.int64)
    del sv
    ns, ls = [ps], [np.log(ps.astype(float))]
    for p in ps[ps <= int(M ** .5) + 1]:
        q, lp = int(p) * int(p), math.log(p)
        while q < M:
            ns.append(np.array([q], np.int64)); ls.append(np.array([lp])); q *= int(p)
    n = np.concatenate(ns); l = np.concatenate(ls); o = np.argsort(n)
    n, l = n[o], l[o]
    _PP = (M, np.log(n.astype(float)), l / np.sqrt(n.astype(float)))
    return _PP[1], _PP[2]


def arch(x, w, T):
    h0 = K(x, w, T)[0]
    top = x + 2 * w
    npts = int(max(40001, 80 * top * (T + np.pi / w) / (2 * np.pi)))
    u = np.linspace(1e-9, top, npts)
    hev = 0.5 * (K(u - x, w, T) + K(u + x, w, T))
    f = (h0 * np.exp(-2 * u) - hev * np.exp(-u / 2)) / (1 - np.exp(-2 * u))
    tail = -0.5 * h0 * math.log(1 - math.exp(-2 * top))
    return -EG * h0 + 2 * (np.trapezoid(f, u) + tail)


def build(x, w, T):
    """Weil matrix Q and Gram matrix G for bumps at log-positions x."""
    x = np.sort(np.asarray(x, float)); n = len(x); dl = x[:, None] - x[None, :]
    LN, WT = primepowers(math.exp(x[-1] - x[0] + 2 * w) + 3)
    A, B = AB(w, T)
    G = K(dl.ravel(), w, T).reshape(n, n)
    pole = A * B * (np.exp(-dl / 2) + np.exp(dl / 2))
    ud, inv = np.unique(np.round(np.abs(dl), 12), return_inverse=True)
    ar = np.zeros(len(ud)); pr = np.zeros(len(ud))
    for i, s in enumerate(ud):
        ar[i] = arch(s, w, T)
        a = np.searchsorted(LN, s - 2 * w); b = np.searchsorted(LN, s + 2 * w, 'right')
        acc = 0.0
        for c0 in range(a, b, 2_000_000):
            c1 = min(b, c0 + 2_000_000)
            acc += np.sum(WT[c0:c1] * K(LN[c0:c1] - s, w, T))
        if s < 2 * w:
            b2 = np.searchsorted(LN, 2 * w - s, 'right')
            acc += np.sum(WT[:b2] * K(LN[:b2] + s, w, T))
        pr[i] = -acc
    Q = pole + ar[inv].reshape(n, n) - math.log(math.pi) * G + pr[inv].reshape(n, n)
    return (Q + Q.T) / 2, G


def room(Q, G, tol=1e-9):
    gv, gV = la.eigh(G)
    k = gv > tol * gv.max()
    S = gV[:, k] / np.sqrt(gv[k])
    return la.eigvalsh(S.T @ Q @ S)[0]
