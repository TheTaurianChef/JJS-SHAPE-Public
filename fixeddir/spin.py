"""Spin the facet at speed omega: frame U_w(T) = diag(e^{-i w T x_k}) (w = 1 the turning/dephased frame, w = 0 the
co-moving frame). In frame w the prime terms carry frequencies +-log n - (1 - w)(x_k - x_l).
For each w: how long the weakest direction stays within overlap 0.99 (in zero gaps), and the Montgomery-Vaughan share
along a direction frozen at a centre height over a stretch of exactly that length (needs < 1).
Usage: python3 spin.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
K0, x = F.K0, F.x; D = x[:, None] - x[None, :]; An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0)
gap = 2*math.pi/math.log(1250/(2*math.pi))
def weak_orig(T): w, V = la.eigh(F.form(T, 0), K0); return np.exp(-1j*T*x)*V[:, 0]       # original frame
def in_frame(v, T, w): return np.exp(1j*w*T*x)*v
def gram(T, w): return K0*np.exp(-1j*(1 - w)*T*D)
def ov(a, b, K): return min(1.0, abs(np.conj(a) @ K @ b)/math.sqrt((np.conj(a) @ K @ a).real*(np.conj(b) @ K @ b).real))
def stay(c, w, dT=0.01):
    v0 = in_frame(weak_orig(c), c, w); K = gram(c, w); t = c
    while t - c < 20:
        t += dT
        if ov(v0, in_frame(weak_orig(t), t, w), K) < 0.99: break
    return t - c
def share(c, w, h):
    wv = in_frame(weak_orig(c), c, w); Wc = np.conj(wv)[:, None]*wv[None, :]
    fr = np.concatenate([(F.LN[:, None, None] - (1 - w)*D[None]).ravel(), (-F.LN[:, None, None] - (1 - w)*D[None]).ravel()])
    co = np.concatenate([(-0.5*F.WT[:, None, None]*An*Wc[None]).ravel(), (-0.5*F.WT[:, None, None]*Bn*Wc[None]).ravel()])
    fr = np.concatenate([fr, -fr]); co = np.concatenate([co, np.conj(co)])
    uk, inv = np.unique(np.round(fr, 9), return_inverse=True); cc = np.zeros(len(uk), complex); np.add.at(cc, inv, co)
    dd = np.full(len(uk), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(uk)); dd[:-1] = np.minimum(dd[:-1], np.diff(uk))
    pis = []
    for T in np.linspace(c - h/2, c + h/2, 9):
        a = np.exp(-1j*(1 - w)*T*x)*wv                     # back to the dephased frame, where form/Pd live
        pis.append((np.conj(a) @ (F.form(T, 0) - F.Pd(T)) @ a).real/(np.conj(a) @ K0 @ a).real)
    nv = (np.conj(wv) @ gram(c, w) @ wv).real
    return np.sum(np.abs(cc)**2*(1 + 3*math.pi/(h*dd)))/nv**2/min(pis)**2
rng = np.random.default_rng(3); centres = rng.uniform(1100, 1400, 6)
print(f"{F.n} bumps, spacing {F.sp}; zero gap {gap:.3f}; 6 centre heights in 1100-1400")
print(f"  {'spin w':>6} {'direction holds (zero gaps)':>28} {'provable share over that stretch':>34}")
for w in (1.0, 0.75, 0.5, 0.25, 0.0, -0.5):
    L = [stay(c, w) for c in centres]; h = max(np.median(L), 0.02)
    sh = [share(c, w, h) for c in centres]
    print(f"  {w:6.2f} {np.median(L)/gap:28.3f} {np.median(sh):34.1f}")
