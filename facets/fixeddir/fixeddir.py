"""Facets with a FIXED hearing direction: can one direction both hear an off-line zero and keep the density proof?

Dense complex facet (spacing sp, reach ~1.1 log T), dephased basis. A fixed weight vector v0 is used at every height.
  on-line room along v0:  r(T) = v0* M(T) v0 / v0* K v0   (all zeros on the line)
  hearing: plant the zero nearest T off the line at 1/2 +- delta (a quartet); heard iff v0* M_delta(T) v0 < 0
  density: pressure along v0 vs the scalar prime polynomial v0* P' v0; Montgomery-Vaughan share over the window
Directions tried: 'flat' (all weights 1), 'meanweak' (weakest direction of the height-averaged form),
'avgweak' (principal direction of the per-height weakest directions).
Usage: python3 fixeddir.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
sys.path.insert(0, '..'); import pside
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 300
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
n = 2
while (n - 1)*sp + 2 < float(__import__('os').environ.get('REACHF', '1.10'))*math.log(Tlo): n += 1
x = sp*np.arange(n); reach = (n - 1)*sp + 2; D = x[:, None] - x[None, :]; K0 = kap(D)
LN, WT = pside.primepowers(math.exp(reach) + 3); m = LN < reach; LN, WT = LN[m].copy(), WT[m].copy()
A = kap(LN[None, None, :] - D[:, :, None]); B = kap(-LN[None, None, :] - D[:, :, None])
def form(T, delta):
    gam = gam_all[np.abs(gam_all - T) < 40]; i0 = int(np.argmin(np.abs(gam - T))); zs = []
    for j, g in enumerate(gam):
        zs += ([delta + 1j*g, -delta + 1j*g, delta - 1j*g, -delta - 1j*g] if (j == i0 and delta > 0) else [1j*g, -1j*g])
    zs = np.array(zs)
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; b = np.exp(-np.conj(zs)[None, :]*x[:, None])*Hc(-np.conj(zs), T)[None, :]
    M = a @ b.conj().T; M = (M + M.conj().T)/2; U = np.exp(-1j*T*x)
    return np.conj(U)[:, None]*M*U[None, :]
def Pd(T): P = -(A @ (WT*np.exp(1j*T*LN)) + B @ (WT*np.exp(-1j*T*LN))); return (P + P.conj().T)/2
Ts = np.linspace(Tlo, Thi, NH); deltas = (0.05, 0.1, 0.2, 0.3, 0.5)
M0 = [form(T, 0) for T in Ts]; Ps = [Pd(T) for T in Ts]; Md = {d: [form(T, d) for T in Ts] for d in deltas}
# candidate directions
Mbar = sum(M0)/NH; w, V = la.eigh(Mbar, K0); meanweak = V[:, 0]
vs = [la.eigh(M, K0)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K0 @ v).real for v in vs)/NH; avgweak = la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]
cands = {'flat': np.ones(n, complex), 'meanweak': meanweak, 'avgweak': avgweak}
def mvshare(v):
    nv = (np.conj(v) @ K0 @ v).real; q = lambda M: (np.conj(v) @ M @ v).real/nv
    r = np.array([q(M) for M in M0]); p = np.array([q(P) for P in Ps]); pi = r - p
    an = np.einsum('k,kln,l->n', np.conj(v), A, v)/nv; bn = np.einsum('k,kln,l->n', np.conj(v), B, v)/nv
    c = np.concatenate([WT*an, WT*bn]); f = np.concatenate([LN, -LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
    dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
    return np.sum(np.abs(c[o])**2*(1 + 3*math.pi/((Thi - Tlo)*dd)))/pi.min()**2, q
if __name__ == '__main__':
    H = Thi - Tlo
    print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, spacing {sp}, reach {reach:.2f}; true (moving) room median {np.median([la.eigvalsh(M, K0)[0] for M in M0]):.2e}")
    print(f"  {'direction':9} {'room med':>9} {'room min':>9} {'MV share':>9}   heard at delta = " + "  ".join(f"{d:4.2f}" for d in deltas))
    for name, v in cands.items():
        nv = (np.conj(v) @ K0 @ v).real; q = lambda M: (np.conj(v) @ M @ v).real/nv
        r = np.array([q(M) for M in M0]); p = np.array([q(P) for P in Ps]); pi = r - p
        an = np.einsum('k,kln,l->n', np.conj(v), A, v)/nv; bn = np.einsum('k,kln,l->n', np.conj(v), B, v)/nv
        c = np.concatenate([WT*an, WT*bn]); f = np.concatenate([LN, -LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
        dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
        mv = np.sum(np.abs(c[o])**2*(1 + 3*math.pi/(H*dd))); share = mv/pi.min()**2
        heard = [np.mean(np.array([q(M) for M in Md[d]]) < 0) for d in deltas]
        print(f"  {name:9} {np.median(r):9.3f} {r.min():9.3f} {share:9.3f}   " + "  ".join(f"{h:4.2f}" for h in heard))
    # reference: the moving weakest direction (what dense facets use)
    heard = [np.mean([la.eigvalsh(M, K0)[0] < 0 for M in Md[d]]) for d in deltas]
    print(f"  {'moving':9} {'':9} {'':9} {'(fails)':>9}   " + "  ".join(f"{h:4.2f}" for h in heard))
