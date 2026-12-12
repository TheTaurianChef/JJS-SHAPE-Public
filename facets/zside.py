"""Zero-side Weil form for one or several facets (used for checks and planted zeros).

Uses the zeros in ../data/zeros1500.npy (they reach height about 1,981)."""
import os
import numpy as np
import scipy.linalg as la

Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'zeros1500.npy'))


def _bh(z, w):
    a = np.pi / w
    z = np.asarray(z, complex)
    small = np.abs(z) < 1e-9
    zz = np.where(small, 1, z)
    return np.where(small, w, np.sinh(zz * w) * a * a / (zz * (zz * zz + a * a)))


def bhat(z, w, T):
    """Fourier-Laplace transform of the tuned bump."""
    return _bh(z, w) if T == 0 else 0.5 * (_bh(z + 1j * T, w) + _bh(z - 1j * T, w))


def form(facets, w, planted=None):
    """facets: list of (positions, T).  planted=(j, delta) moves zero j to 1/2 + delta."""
    Lc = np.mean(np.concatenate([L for L, _ in facets]))
    rest = Z if planted is None else np.delete(Z, planted[0])
    zs = 1j * rest
    V = np.concatenate([np.exp(np.outer(L - Lc, zs)) * bhat(zs, w, T)[None, :] for L, T in facets])
    Q = 2 * np.real(V @ V.conj().T)
    if planted is not None:
        j, dl = planted
        g = Z[j]
        for z in (dl + 1j * g, -dl + 1j * g, dl - 1j * g, -dl - 1j * g):
            a = np.concatenate([np.exp((L - Lc) * z) * bhat(z, w, T) for L, T in facets])
            b = np.concatenate([np.exp(-(L - Lc) * z) * bhat(-z, w, T) for L, T in facets])
            Q += np.real(np.outer(a, b))
    return (Q + Q.T) / 2


def gram(facets, w):
    u = np.linspace(-w, w, 4001); du = u[1] - u[0]
    base = np.cos(np.pi * u / (2 * w)) ** 2
    lag = np.arange(4001) * du
    P = [base * np.cos(T * u) for _, T in facets]
    off = np.cumsum([0] + [len(L) for L, _ in facets])
    G = np.zeros((off[-1],) * 2)
    for a, (La, _) in enumerate(facets):
        for b, (Lb, _) in enumerate(facets):
            if b < a:
                continue
            c = (np.correlate(P[a], P[b], 'full') * du)[4000:]
            blk = np.interp(np.abs(La[:, None] - Lb[None, :]), lag, c, right=0.0)
            G[off[a]:off[a + 1], off[b]:off[b + 1]] = blk
            G[off[b]:off[b + 1], off[a]:off[a + 1]] = blk.T
    return G


def whiten(G, tol=1e-9):
    gv, gV = la.eigh(G)
    k = gv > tol * gv.max()
    return gV[:, k] / np.sqrt(gv[k])


def room(facets, w, planted=None, S=None):
    S = whiten(gram(facets, w)) if S is None else S
    return la.eigvalsh(S.T @ form(facets, w, planted) @ S)[0]


def delta_crit(facets, w, j, hi=0.45, steps=26):
    """Smallest offset at which a planted zero j drives the room negative (None if never)."""
    S = whiten(gram(facets, w))
    if room(facets, w, (j, hi), S) >= 0:
        return None
    lo = 1e-4
    for _ in range(steps):
        m = (lo + hi) / 2
        if room(facets, w, (j, m), S) < 0:
            hi = m
        else:
            lo = m
    return hi
