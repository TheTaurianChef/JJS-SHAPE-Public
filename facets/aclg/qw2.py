# ACLG window form QW_lambda, closed-form matrix in the periodic log-Fourier basis (Appendix D style).
# Q_nm = int_0^L G_nm(y) rho(y) dy - sum_p a_p G_nm(y_p),  G_nm = (sin_n - sin_m)/(pi(m-n)), n != m
# Q_nn = int 2(1-y/L)cos_n 2cosh(y/2) - [(log4pi+g) + int (2(1-y/L)cos_n - 2e^{-y/2}) k - 2 atanh(e^-L)] - sum a 2(1-y/L)cos_n(y_p)
import numpy as np, math, sys
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
EG = 0.5772156649015329
def primes_upto(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n**.5) + 1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
def nodes(L, pieces=4000, deg=12):
    x, w = leggauss(deg); e = np.linspace(0, L, pieces + 1)
    a, b = e[:-1, None], e[1:, None]
    return ((a + b)/2 + (b - a)/2*x).ravel(), ((b - a)/2*w).ravel()
def build(l2, N):
    L = math.log(l2); y, w = nodes(L)
    k = np.exp(y/2)/(np.exp(y) - np.exp(-y))
    rho = 2*np.cosh(y/2) - k
    pts = [(m*math.log(p), math.log(p)*p**(-m/2)) for p in primes_upto(int(l2)) for m in range(1, 60) if p**m <= l2]
    ns = np.arange(-N, N + 1)
    Sn = np.array([np.sum(w*rho*np.sin(2*math.pi*n*y/L)) - sum(a*math.sin(2*math.pi*n*yp/L) for yp, a in pts) for n in ns])
    D = ns[None, :] - ns[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = (Sn[:, None] - Sn[None, :])/(math.pi*D)
    for i, n in enumerate(ns):
        c = np.cos(2*math.pi*n*y/L); t = 2*(1 - y/L)*c
        WR = math.log(4*math.pi) + EG + np.sum(w*(t - 2*np.exp(-y/2))*k) - 2*math.atanh(math.exp(-L))
        Q[i, i] = np.sum(w*t*2*np.cosh(y/2)) - WR - sum(a*2*(1 - yp/L)*math.cos(2*math.pi*n*yp/L) for yp, a in pts)
    # real basis: b0, cos_j, sin_j  (even: b0, cos; odd: sin)
    U = np.zeros((2*N + 1, 2*N + 1), complex); idx = {n: i for i, n in enumerate(ns)}
    U[idx[0], 0] = 1; ev = [0]; od = []
    for j in range(1, N + 1):
        U[idx[j], 2*j - 1] = U[idx[-j], 2*j - 1] = 1/math.sqrt(2); ev.append(2*j - 1)
        U[idx[j], 2*j] = -1j/math.sqrt(2); U[idx[-j], 2*j] = 1j/math.sqrt(2); od.append(2*j)
    R = (U.conj().T @ Q @ U); assert np.abs(R.imag).max() < 1e-8, np.abs(R.imag).max()
    R = R.real; R = (R + R.T)/2
    return R[np.ix_(ev, ev)], R[np.ix_(od, od)], ns, L
if __name__ == "__main__":
    paper = {5: (0.853, 0.767), 50: (0.310, 0.273), 100: (0.234, 0.195), 150: (0.199, 0.198)}
    for l2 in (5, 50, 100, 150):
        for N in (int(2*l2 + 40), int(3*l2 + 80)):
            E, O, _, _ = build(l2, N)
            e = eigh(E, eigvals_only=True); o = eigh(O, eigvals_only=True)
            m = int(l2)
            print(f"l^2={l2} N={N}: even eps({m+1})={e[m]:.4f} odd eps({m})={o[m-1]:.4f} paper {paper[l2]} | #even<1e-3: {np.sum(e<1e-3)} (paper {m-1}+?), #odd<1e-3: {np.sum(o<1e-3)} | min {e[0]:.2e} {o[0]:.2e}", flush=True)
