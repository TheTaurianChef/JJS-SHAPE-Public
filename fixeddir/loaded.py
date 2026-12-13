"""Loading the die: how much of the worst-direction (fourth-moment) bound lies inside Montgomery's range.
Montgomery's pair correlation covers frequencies |alpha| < 1, alpha = frequency / log T (prime sums of length < T);
beyond |alpha| = 1 is the conjecture (lengths T to T^2). The entries of X^2 (X = whitened prime part) are Dirichlet
polynomials with frequencies log n +- log m; split their mass and their Montgomery-Vaughan bound by |alpha| < 1 and > 1.
Usage: python3 loaded.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
n = F.n; e, U = la.eigh(F.K0); C = U @ np.diag(e**-.5) @ U.conj().T; H = F.Thi - F.Tlo; lT = math.log(F.Tlo)
pim = min(la.eigvalsh(M0 - P, F.K0)[0] for M0, P in zip(F.M0, F.Ps))
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0)
alpha = -0.5*F.WT[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1))))
a = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C); G = np.concatenate([a, np.conj(np.transpose(a, (0, 2, 1)))])
fr = np.concatenate([F.LN, -F.LN]); S = (fr[:, None] + fr[None, :]).ravel(); uk, inv = np.unique(np.round(S, 9), return_inverse=True)
d = np.full(len(uk), np.inf); d[1:] = np.minimum(d[1:], np.diff(uk)); d[:-1] = np.minimum(d[:-1], np.diff(uk)); w = 1 + 3*math.pi/(H*d)
inside = np.abs(uk) < lT
mass = np.zeros(2); mv = np.zeros(2)
for r in range(n):
    for s in range(n):
        c = np.zeros(len(uk), complex); np.add.at(c, inv, (G[:, r, :] @ G[:, :, s].T).ravel()); m2 = np.abs(c)**2
        mass += [m2[inside].sum(), m2[~inside].sum()]; mv += [(m2*w)[inside].sum(), (m2*w)[~inside].sum()]
tot_mass, tot_mv = mass.sum(), mv.sum()
print(f"T in [{F.Tlo:g},{F.Thi:g}], {n} bumps, spacing {F.sp}; log T = {lT:.2f}; {len(uk)} distinct frequencies, {inside.mean()*100:.0f}% inside |alpha| < 1")
print(f"  fourth-moment mass inside Montgomery's range: {mass[0]/tot_mass*100:.1f}%   beyond it: {mass[1]/tot_mass*100:.1f}%")
print(f"  its Montgomery-Vaughan bound inside: {mv[0]/tot_mv*100:.1f}%   beyond: {mv[1]/tot_mv*100:.1f}%")
print(f"  provable share (E tr X^4)^1/2 / pi^2: whole {math.sqrt(tot_mv)/pim**2:.2f}; inside part alone {math.sqrt(mv[0])/pim**2:.2f}; beyond part alone {math.sqrt(mv[1])/pim**2:.2f}")
print(f"  loss factor of the bound over the plain mass: inside {mv[0]/mass[0]:.1f}x, beyond {mv[1]/mass[1]:.1f}x")
