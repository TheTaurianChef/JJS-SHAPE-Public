"""Rain test in the co-moving frame. The dephased basis turns with T (factor e^{-iTx_k}); undo it, so each zero's pattern
e^{-i gamma x_k} stays fixed and the weakest direction should only move when the set of nearest zeros changes.
 1. velocity in this frame, and how long the direction stays put (overlap 0.99 / 0.9)
 2. frozen-direction Montgomery-Vaughan share over intervals of length h (frequencies log n - (x_k - x_l), merged)
Usage: python3 rain2.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
K0, x = F.K0, F.x; D = x[:, None] - x[None, :]
U = lambda T: np.exp(-1j*T*x)
def weak_orig(T):
    w, V = la.eigh(F.form(T, 0), K0); return U(T)*V[:, 0]          # v = U v'
def ov(T1, v1, T2, v2):   # Gram at T1 in the original frame: K_T = U K0 U^H
    a = np.conj(U(T1))*v1; b = np.conj(U(T1))*v2
    return min(1.0, abs(np.conj(a) @ K0 @ b)/math.sqrt((np.conj(a) @ K0 @ a).real*(np.conj(b) @ K0 @ b).real))
Tc0, dT = 1200.0, 0.02; Ts = np.arange(Tc0, Tc0 + 20, dT); vs = [weak_orig(T) for T in Ts]
spd = np.array([math.acos(ov(Ts[i], vs[i], Ts[i], vs[i+1]))/dT for i in range(len(Ts) - 1)])
g = F.gam_all[(F.gam_all > Tc0 - 50) & (F.gam_all < Tc0 + 70)]; gap = np.mean(np.diff(g)); mids = (g[1:] + g[:-1])/2
Tm = Ts[:-1] + dT/2; dm = np.array([np.min(np.abs(mids - t)) for t in Tm])
print(f"1. co-moving frame: speed median {np.median(spd):.3f} rad per unit T, 90th pct {np.percentile(spd,90):.2f}, max {spd.max():.1f}; turns {np.sum(spd)*dT:.1f} rad in 20 units")
for lo, hi in ((0, .05), (.05, .15), (.15, .6)):
    s = (dm/gap >= lo) & (dm/gap < hi); print(f"   within [{lo},{hi}) zero-gaps of a midpoint between zeros: mean speed {spd[s].mean():.3f}  ({s.mean()*100:.0f}% of heights)")
st = {0.99: [], 0.9: []}
for i in range(0, len(Ts), 25):
    for thr in st:
        j = i
        while j + 1 < len(Ts) and ov(Ts[i], vs[i], Ts[i], vs[j + 1]) >= thr: j += 1
        st[thr].append((j - i)*dT)
print(f"   stays within overlap 0.99 for a median {np.median(st[0.99]):.2f} units of T, within 0.9 for {np.median(st[0.9]):.2f} (zero gap {gap:.2f})")
# 2. frozen original-frame direction: scalar prime polynomial v^H P_orig(T) v, P_orig = U P' U^H
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0)
def share(v, c, h):
    Wc = (np.conj(v)[:, None]*v[None, :])                     # weights conj(v_k) v_l
    fr = np.concatenate([(F.LN[:, None, None] - D[None]).ravel(), (-F.LN[:, None, None] - D[None]).ravel()])
    co = np.concatenate([(-0.5*F.WT[:, None, None]*An*Wc[None]).ravel(), (-0.5*F.WT[:, None, None]*Bn*Wc[None]).ravel()])
    fr = np.concatenate([fr, -fr]); co = np.concatenate([co, np.conj(co)])          # Hermitian part
    key = np.round(fr, 9); uk, inv = np.unique(key, return_inverse=True); cc = np.zeros(len(uk), complex); np.add.at(cc, inv, co)
    dd = np.full(len(uk), np.inf); dd[1:] = np.minimum(dd[1:], np.diff(uk)); dd[:-1] = np.minimum(dd[:-1], np.diff(uk))
    grid = np.linspace(c - h/2, c + h/2, 41 if h > 5 else 21); pis = []
    for T in grid:
        a = np.conj(U(T))*v; nv = (np.conj(a) @ K0 @ a).real
        pis.append((np.conj(a) @ (F.form(T, 0) - F.Pd(T)) @ a).real/nv); nvc = nv
    a = np.conj(U(c))*v; nv = (np.conj(a) @ K0 @ a).real
    return np.sum(np.abs(cc)**2*(1 + 3*math.pi/(h*dd)))/nv**2/min(pis)**2
print("2. frozen direction in the co-moving frame; Montgomery-Vaughan share over an interval of length h")
rng = np.random.default_rng(2); centres = rng.uniform(1100, 1400, 12)
for h in (500, 50, 5, 1):
    print(f"   h = {h:4d}: share median {np.median([share(weak_orig(c), c, h) for c in centres]):10.2f}  (needs < 1)")
