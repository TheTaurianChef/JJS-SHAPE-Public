"""Coupling tests. Cut the facet into k consecutive pieces. D = block diagonal of the form (the pieces on their own),
E = D^-1/2 (M - D) D^-1/2 the coupling. M >= 0 iff 1 + lambda_min(E) >= 0, so slack = lambda_min(D^-1/2 M D^-1/2).
Reports per k: worst piece's provable Frobenius MV share; coupling slack (median, min); provable vs measured share of
the coupling's prime part (Frobenius, whitened by the pieces' Gram blocks, against the pieces' smallest pressure).
And for k = 2: which primes carry the coupling's prime part (share of its mean square by size of n).
Usage: python3 pieces.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
n = F.n; H = F.Thi - F.Tlo
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0)
alpha = -0.5*F.WT[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1)))); alphaH = np.conj(np.transpose(alpha, (0, 2, 1)))
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
wmv = np.empty(len(f)); wmv[o] = 1 + 3*math.pi/(H*dd); wp, wm = wmv[:len(F.LN)], wmv[len(F.LN):]
def whiten(K): e, U = la.eigh(K); return U @ np.diag(e**-.5) @ U.conj().T
def blockC(parts):
    C = np.zeros((n, n), complex)
    for I in parts: C[np.ix_(I, I)] = whiten(F.K0[np.ix_(I, I)])
    return C
def mv_terms(C, mask):   # per-prime-power contributions to the MV bound of E||(C^* P C) * mask||_F^2
    Xp = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C)*mask; Xm = np.einsum('ka,nkl,lb->nab', np.conj(C), alphaH, C)*mask
    return np.sum(np.abs(Xp)**2, (1, 2)), np.sum(np.abs(Xm)**2, (1, 2))
print(f"T in [{F.Tlo:g},{F.Thi:g}], {n} bumps, spacing {F.sp}, {len(F.Ts)} heights")
print(f"  {'pieces':>6} {'worst piece share (provable)':>29} {'coupling slack median / min':>28} {'coupling prime part: measured / PROVABLE':>42}")
for k in sorted({2, 4, n}):
    parts = np.array_split(np.arange(n), k); C = blockC(parts)
    same = np.zeros((n, n), bool)
    for I in parts: same[np.ix_(I, I)] = True
    cross = (~same).astype(float)
    piece_sh, pis = [], []
    for I in parts:
        if len(I) == 1 and False: continue
        K = F.K0[np.ix_(I, I)]; Ci = whiten(K)
        pim = min(la.eigvalsh((M - P)[np.ix_(I, I)], K)[0] for M, P in zip(F.M0, F.Ps)); pis.append(pim)
        Xp = np.einsum('ka,nkl,lb->nab', np.conj(Ci), alpha[:, I][:, :, I], Ci); Xm = np.einsum('ka,nkl,lb->nab', np.conj(Ci), alphaH[:, I][:, :, I], Ci)
        piece_sh.append(np.sum(np.abs(Xp)**2*wp[:, None, None] + np.abs(Xm)**2*wm[:, None, None])/pim**2)
    slack = []
    for M in F.M0:
        Dh = np.zeros((n, n), complex)
        for I in parts: Dh[np.ix_(I, I)] = whiten(M[np.ix_(I, I)])
        slack.append(la.eigvalsh(Dh @ M @ Dh)[0])
    slack = np.array(slack); pm = min(pis)
    meas = np.mean([np.sum(np.abs((C.conj().T @ P @ C)*cross)**2) for P in F.Ps])/pm**2
    tp, tm = mv_terms(C, cross); prov = np.sum(tp*wp + tm*wm)/pm**2
    print(f"  {k:6d} {max(piece_sh):29.3f} {np.median(slack):17.4f} / {slack.min():.4f} {meas:22.3f} / {prov:.3f}")
    if k == 2:
        mass = tp + tm; lnT = math.log(F.Tlo); tot = mass.sum()
        cuts = [(0, .5), (.5, .75), (.75, 1.0), (1.0, 9)]
        print("     coupling prime mass by size of n: " + ", ".join(f"n in T^[{a:g},{b if b < 9 else 'max'}): {mass[(F.LN >= a*lnT) & (F.LN < b*lnT)].sum()/tot*100:.0f}%" for a, b in cuts))
