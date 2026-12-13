"""Heavy drops: collect the weakest directions over a window of W heights into one direction (principal direction of
their averaged projector), held fixed across the window (dephased frame, where the prime sums oscillate).
For each weight W: hearing (nearest zero planted at 1/2 + delta, at 6 heights inside the window) with the heavy drop vs
the exact moving direction, and the Montgomery-Vaughan share along the heavy drop over its own window (length W).
Usage: python3 heavydrop.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
K0 = F.K0
def weak(T): return la.eigh(F.form(T, 0), K0)[1][:, 0]
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
q = lambda v, M: (np.conj(v) @ M @ v).real/(np.conj(v) @ K0 @ v).real
rng = np.random.default_rng(4); centres = rng.uniform(1100, 1400, 8); dels = (0.1, 0.2, 0.3)
print(f"T around 1100-1400, {F.n} bumps, spacing {F.sp}; 8 windows per weight, 6 test heights each")
print(f"  {'drop weight W':>13} {'MV share over W':>16}   heard by heavy drop at delta " + " / ".join(f"{d}" for d in dels) + "   (moving direction)")
for W in (0.25, 1, 4, 16, 64, 256):
    shares, hh, hm = [], {d: [] for d in dels}, {d: [] for d in dels}
    for c in centres:
        samp = np.linspace(c - W/2, c + W/2, 41); vs = [weak(T) for T in samp]
        Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ K0 @ v).real for v in vs)/len(vs)
        v = la.eigh(K0 @ Pr @ K0, K0)[1][:, -1]; nv = (np.conj(v) @ K0 @ v).real
        an = np.einsum('k,kln,l->n', np.conj(v), F.A, v)/nv; bn = np.einsum('k,kln,l->n', np.conj(v), F.B, v)/nv
        cc = np.concatenate([F.WT*an, F.WT*bn]); mv = np.sum(np.abs(cc[o])**2*(1 + 3*math.pi/(W*dd)))
        pi = min(q(v, F.form(T, 0) - F.Pd(T)) for T in samp[::4]); shares.append(mv/pi**2)
        for T in np.linspace(c - W/2, c + W/2, 6):
            for d in dels:
                Md = F.form(T, d); hh[d].append(q(v, Md) < 0); hm[d].append(la.eigvalsh(Md, K0)[0] < 0)
    print(f"  {W:13g} {np.median(shares):16.2f}   " + " / ".join(f"{np.mean(hh[d]):.2f}" for d in dels) + "   (" + " / ".join(f"{np.mean(hm[d]):.2f}" for d in dels) + ")")
