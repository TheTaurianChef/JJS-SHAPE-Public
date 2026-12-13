"""Isolation of the weak direction: is it set by the few zeros nearest the height?

Dense hearing facet (complex bumps, spacing sp, reach ~1.1 log T), dephased basis, zero side only.
For each cutoff R, rebuild the form from zeros with |gamma - T| < R and compare with the full form (R = 40):
  zeros used, overlap of the weakest direction with the full one, the room it gives.
Also: eigenvalue profile of the full form (how many directions are weak), and the effective number of distinct
weak directions across heights (participation ratio of the averaged projector).
Usage: python3 isolate.py T_lo T_hi spacing [heights]"""
import sys, math, json, numpy as np, scipy.linalg as la
Tlo, Thi, sp = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); NH = int(sys.argv[4]) if len(sys.argv) > 4 else 300
gam_all = np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)
kap = lambda u: np.where(np.abs(u) >= 2, 0.0, ((2 - np.abs(u))*(1 + np.cos(np.pi*u)/2) + 3/(2*np.pi)*np.sin(np.pi*np.abs(u)))/4)
E = lambda a: np.where(np.abs(a) < 1e-12, 2.0, 2*np.sinh(a)/np.where(np.abs(a) < 1e-12, 1, a))
Hc = lambda z, T: 0.5*E(z + 1j*T) + 0.25*E(z + 1j*T + 1j*np.pi) + 0.25*E(z + 1j*T - 1j*np.pi)
n = 2
while (n - 1)*sp + 2 < 1.10*math.log(Tlo): n += 1
x = sp*np.arange(n); K0 = kap(x[:, None] - x[None, :])
def form(T, R):
    gam = gam_all[np.abs(gam_all - T) < R]; zs = np.concatenate([1j*gam, -1j*gam])
    a = np.exp(zs[None, :]*x[:, None])*Hc(zs, T)[None, :]; b = np.exp(-np.conj(zs)[None, :]*x[:, None])*Hc(-np.conj(zs), T)[None, :]
    M = a @ b.conj().T; M = (M + M.conj().T)/2; U = np.exp(-1j*T*x)
    return np.conj(U)[:, None]*M*U[None, :], len(gam)
ov = lambda u, v: abs(np.conj(u) @ K0 @ v)/math.sqrt((np.conj(u) @ K0 @ u).real*(np.conj(v) @ K0 @ v).real)
Rs = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0)
Ts = np.linspace(Tlo, Thi, NH); res = {R: [] for R in Rs}; eigs = []; vfull = []
for T in Ts:
    out = {}
    for R in Rs:
        M, m = form(T, R); w, V = la.eigh(M, K0); out[R] = (w, V[:, 0], m)
    wf, vf, _ = out[40.0]; eigs.append(wf); vfull.append(vf)
    for R in Rs:
        w, v, m = out[R]; res[R].append((m, ov(v, vf), w[0], wf[0]))
print(f"T in [{Tlo:g},{Thi:g}], {NH} heights, n = {n} bumps, spacing {sp}, reach {(n-1)*sp+2:.2f}")
print("  cutoff R  zeros used  overlap with full direction (median / 10th pct)  room_R / room_full (median)")
for R in Rs:
    a = np.array(res[R]); print(f"  {R:6.1f}    {np.median(a[:,0]):6.1f}       {np.median(a[:,1]):.3f} / {np.percentile(a[:,1],10):.3f}                       {np.median(a[:,2]/a[:,3]):9.3f}")
eigs = np.array(eigs); med = np.median(eigs, 0)
print("  eigenvalues of the full form, median over heights (weakest first):", " ".join(f"{e:.3g}" for e in med))
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K0 @ v).real for v in vfull)/NH
lam = np.clip(la.eigvalsh(K0 @ Pr @ K0, K0), 0, None); lam = lam/lam.sum()
print(f"  weak directions across heights: effective number {1/np.sum(lam**2):.2f} of {n} (participation ratio); top shares", " ".join(f"{l:.2f}" for l in sorted(lam)[::-1][:5]))
