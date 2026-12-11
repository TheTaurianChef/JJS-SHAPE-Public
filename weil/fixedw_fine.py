"""Weil form on primorial bumps at FIXED width w (bumps may overlap).
Archimedean term for an offset pair x uses the general even-function formula:
  W(h) = -gamma h(0) + 2 int_0^inf (h(0) e^{-2u} - hev(u) e^{-u/2}) / (1 - e^{-2u}) du,
  with h(u) = K(u - x), hev = (K(u-x)+K(u+x))/2, h(0) = K(x).
Prime term: -sum Lambda(n)/sqrt(n) (K(log n - x) + K(log n + x)).
Smallest eigenvalue is taken relative to ||g||^2 (Gram matrix), on the subspace where the
Gram matrix is well conditioned."""
import numpy as np, math, scipy.linalg as la, sys, time
from weil import lam_mangoldt
EG = 0.5772156649015329
POW = 2
PROFILE = None
def prof(z):
    if PROFILE is not None: return PROFILE(z)
    return np.clip(np.cos(np.pi * z / 2), 0, None)**POW

def build(N, w, D=None, only=None):
    if D is None: D = np.array([d for d in range(1, N + 1) if N % d == 0])
    D = np.array(sorted(set(float(x) for x in D)), dtype=float); L = np.log(D); m = len(D)
    sg = np.linspace(0, 2 * w, 16001)
    def Kx(s):
        v = np.linspace(-w, w - s, 16001)
        return np.trapezoid(prof(v / w) * prof((v + s) / w), v)
    Ktab = np.array([Kx(s) for s in sg])
    def K(s):
        s = np.abs(np.asarray(s, float)); o = np.interp(s, sg, Ktab); o[s >= 2 * w] = 0; return o
    U = np.linspace(-w, w, 16001); ph = prof(U / w)
    A = np.trapezoid(ph * np.exp(-U / 2), U); B = np.trapezoid(ph * np.exp(U / 2), U)
    Lam = lam_mangoldt(int(D.max() / D.min() * math.exp(2 * w)) + 3); ns = np.nonzero(Lam)[0]
    if only is not None: ns = np.array([n for n in ns if any(n % p == 0 for p in only)], dtype=int)
    ls = np.log(ns)
    lw = Lam[ns] / np.sqrt(ns)
    dl = L[:, None] - L[None, :]; ax = np.round(np.abs(dl), 12)
    ud, inv = np.unique(ax, return_inverse=True)
    arch = np.zeros(len(ud)); prime = np.zeros(len(ud))
    for i, x in enumerate(ud):
        h0 = float(K(np.array([x]))[0]); top = x + 2 * w
        u = np.linspace(1e-8, top, 160001 if x < 2 * w else 16001)
        hev = 0.5 * (K(u - x) + K(u + x))
        f = (h0 * np.exp(-2 * u) - hev * np.exp(-u / 2)) / (1 - np.exp(-2 * u))
        tail = -0.5 * h0 * math.log(1 - math.exp(-2 * top))
        arch[i] = -EG * h0 + 2 * (np.trapezoid(f, u) + tail)
        prime[i] = -np.sum(lw * (K(ls - x) + K(ls + x)))
    pole = A * B * (np.outer(D**-0.5, D**0.5) + np.outer(D**0.5, D**-0.5))
    G = K(dl.ravel()).reshape(m, m)
    Q = pole + arch[inv].reshape(m, m) - math.log(math.pi) * G + prime[inv].reshape(m, m)
    return D, L, Q, G, U, ph

def smallest(Q, G, P=None, tol=1e-9):
    if P is not None:
        Q = P.T @ Q @ P; G = P.T @ G @ P
    gv, gV = la.eigh(G); keep = gv > tol * gv.max()
    S = gV[:, keep] / np.sqrt(gv[keep])          # whitening on the well-conditioned part
    return la.eigvalsh(S.T @ Q @ S)[0], int(keep.sum())

def run(N, w, check=False):
    t0 = time.time()
    D, L, Q, G, U, ph = build(N, w)
    msg = ''
    if check:
        Z = np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','data','zeros1500.npy'))
        Fz = np.array([np.trapezoid(ph * np.exp(1j * g * U), U) for g in Z])
        Qz = 2 * np.einsum('k,ijk->ij', np.abs(Fz)**2, np.cos(Z[None, None, :] * (L[:, None, None] - L[None, :, None])))
        msg = f' | max |Q - zeros| {np.max(np.abs(Q - Qz)):.2e} (scale {np.max(np.abs(Q)):.3f})'
    ev, n = smallest(Q, G)
    P = la.null_space(np.vstack([D**-0.5, D**0.5]))
    evp, _ = smallest(Q, G, P)
    print(f'N={N:>7} w={w}: {len(D):>3} divisors, {n:>3} usable | smallest {ev:.3e} | pole-free {evp:.3e}{msg} ({time.time()-t0:.0f}s)', flush=True)
    return ev, evp

if __name__ == '__main__':
    w = float(sys.argv[1]); chk = '--check' in sys.argv
    for N in [int(a) for a in sys.argv[2:] if not a.startswith('--')]:
        run(N, w, chk)
