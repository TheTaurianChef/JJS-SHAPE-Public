"""Path 1: direction-aware look at the dense hearing facets.

Work in the dephased basis U = diag(e^{-iT x_k}): Gram becomes the fixed kappa(x_k - x_l), the prime part becomes
a Dirichlet polynomial with frequencies log n (zero mean in T), the pressure Pi' varies slowly.
Reports, over heights T in [T_lo, T_hi]:
  1. how slowly the pressure moves, and the size of the mean prime part
  2. the weakest direction v(T) of the full form M' (the room direction): is it stable across T?
  3. along a FIXED direction v0 (average room direction): pressure v0*Pi'v0 vs the scalar prime polynomial v0*P'v0,
     the share of heights where it fails, and the Montgomery-Vaughan prediction for its mean square.
Usage: python3 direction.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 500
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
n = 2
while (n - 1)*sp + 2 < 1.10*math.log(Tlo): n += 1
x = sp*np.arange(n); reach = (n - 1)*sp + 2; D = x[:, None] - x[None, :]; K0 = kap(D)
LN, WT = pside.primepowers(math.exp(reach) + 3); m = LN < reach; LN, WT = LN[m].copy(), WT[m].copy()
# dephased prime part: P'_kl = -sum Lambda/sqrt n [n^{iT} kap(log n - d) + n^{-iT} kap(-log n - d)]
A = kap(LN[None, None, :] - D[:, :, None]); B = kap(-LN[None, None, :] - D[:, :, None])
def Pd(T): return -(A @ (WT*np.exp(1j*T*LN)) + B @ (WT*np.exp(-1j*T*LN)))
def Md(T):
    gam = gam_all[np.abs(gam_all - T) < 40]; zs = np.concatenate([1j*gam, -1j*gam])
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; b = np.exp(-np.conj(zs)[None, :]*x[:, None])*Hc(-np.conj(zs), T)[None, :]
    M = a @ b.conj().T; M = (M + M.conj().T)/2; U = np.exp(-1j*T*x)
    return np.conj(U)[:, None]*M*U[None, :]
Ts = np.linspace(Tlo, Thi, NH); Ms, Ps, Pis, vs, rooms = [], [], [], [], []
for T in Ts:
    M = Md(T); P = Pd(T); P = (P + P.conj().T)/2; Pi = M - P
    w, V = la.eigh(M, K0); Ms.append(M); Ps.append(P); Pis.append(Pi); vs.append(V[:, 0]); rooms.append(w[0])
Pis, Ps, vs, rooms = np.array(Pis), np.array(Ps), np.array(vs), np.array(rooms)
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, spacing {sp}, reach {reach:.2f}, {len(LN)} prime powers")
print(f"  1. pressure drift over the window: {la.norm(Pis[-1] - Pis[0])/la.norm(Pis[0]):.3f} (relative); mean prime part |E P'| / typical |P'|: {la.norm(Ps.mean(0))/np.mean([la.norm(p) for p in Ps]):.3f}")
ov = lambda u, v: abs(np.conj(u) @ K0 @ v)/math.sqrt((np.conj(u) @ K0 @ u).real*(np.conj(v) @ K0 @ v).real)
ref = vs[np.argmin(rooms)]; ovs = np.array([ov(ref, v) for v in vs]); nb = np.array([ov(vs[i], vs[i+1]) for i in range(NH - 1)])
print(f"  2. room direction: overlap with the worst-height direction median {np.median(ovs):.3f}, min {ovs.min():.3f}; neighbouring heights median {np.median(nb):.3f}")
# fixed direction: principal eigenvector of the averaged projector
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K0 @ v).real for v in vs)/NH
w, V = la.eigh(Pr, la.inv(K0)) if False else la.eigh(K0 @ Pr @ K0, K0); v0 = V[:, -1]; v0 = v0/math.sqrt((np.conj(v0) @ K0 @ v0).real)
pi0 = np.array([(np.conj(v0) @ Pi @ v0).real for Pi in Pis]); p0 = np.array([(np.conj(v0) @ P @ v0).real for P in Ps])
r0 = pi0 + p0
# MV mean-square prediction for the scalar polynomial v0* P' v0 = -sum Lambda/sqrt n (n^{iT} a_n + n^{-iT} b_n)
an = np.einsum('k,kln,l->n', np.conj(v0), A, v0); bn = np.einsum('k,kln,l->n', np.conj(v0), B, v0)
c = np.concatenate([WT*an, WT*bn]); f = np.concatenate([LN, -LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
H = Thi - Tlo; mv = np.sum(np.abs(c[o])**2*(1 + 3*math.pi/(H*dd)))
print(f"  3. fixed direction v0: pressure along v0 min {pi0.min():.4f}, median {np.median(pi0):.4f}")
print(f"     scalar prime polynomial: rms {math.sqrt(np.mean(p0**2)):.4f} (MV bound on mean square -> rms {math.sqrt(mv):.4f}), min {p0.min():.4f}")
print(f"     room along v0: min {r0.min():.4f}, median {np.median(r0):.4f}; fails (<0) at {np.mean(r0 < 0):.3f} of heights;  Markov share {np.mean(p0**2)/pi0.min()**2:.3f} (MV {mv/pi0.min()**2:.3f})")
print(f"     true room min {rooms.min():.2e}, median {np.median(rooms):.2e}")
