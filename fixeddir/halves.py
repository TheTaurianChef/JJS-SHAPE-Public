"""Cut the facet in half: left bumps L, right bumps R. Full form M = [[M_L, M_LR], [M_RL, M_R]] is positive iff
M_L > 0, M_R > 0 and the coupling rho = sigma_max(M_L^{-1/2} M_LR M_R^{-1/2}) < 1.
Reports: each half's room, hearing, and provable Frobenius MV share (prime part / pressure); the coupling rho over
heights (1 - rho is the slack the cut leaves); and the coupling's prime part, provable vs measured.
Usage: python3 halves.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
n = F.n; h = n // 2; L = np.arange(h); R = np.arange(h, n); H = F.Thi - F.Tlo
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0)
alpha = -0.5*F.WT[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1))))
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs))
wmv = np.empty(len(f)); wmv[o] = 1 + 3*math.pi/(H*dd); wp, wm = wmv[:len(F.LN)], wmv[len(F.LN):]
def whiten(K): e, U = la.eigh(K); return U @ np.diag(e**-.5) @ U.conj().T
def mv_block(CL, CR, I, J):   # MV bound on E ||CL^* P[I,J] CR||_F^2
    a = alpha[:, I][:, :, J]; b = np.conj(np.transpose(alpha, (0, 2, 1)))[:, I][:, :, J]
    Xp = np.einsum('ka,nkl,lb->nab', np.conj(CL), a, CR); Xm = np.einsum('ka,nkl,lb->nab', np.conj(CL), b, CR)
    return np.sum(np.abs(Xp)**2*wp[:, None, None] + np.abs(Xm)**2*wm[:, None, None])
print(f"T in [{F.Tlo:g},{F.Thi:g}], {n} bumps cut into {h} + {n-h}, spacing {F.sp}; full facet room median {np.median([la.eigvalsh(M, F.K0)[0] for M in F.M0]):.2e}")
for name, I in (("left half", L), ("right half", R)):
    K = F.K0[np.ix_(I, I)]; C = whiten(K)
    rooms = [la.eigvalsh(M[np.ix_(I, I)], K)[0] for M in F.M0]
    pis = [la.eigvalsh((M - P)[np.ix_(I, I)], K)[0] for M, P in zip(F.M0, F.Ps)]; pim = min(pis)
    emp = np.mean([np.sum(np.abs(C.conj().T @ P[np.ix_(I, I)] @ C)**2) for P in F.Ps])
    heard = {d: np.mean([la.eigvalsh(Md[np.ix_(I, I)], K)[0] < 0 for Md in F.Md[d]]) for d in (0.05, 0.1, 0.2, 0.3)}
    print(f"  {name:10s}: room median {np.median(rooms):.3f} | heard d=.05/.1/.2/.3 " + "/".join(f"{heard[d]:.2f}" for d in (0.05, 0.1, 0.2, 0.3))
          + f" | Frobenius share empirical {emp/pim**2:.3f}, PROVABLE {mv_block(C, C, I, I)/pim**2:.3f}")
rho = []
for M in F.M0:
    ML, MR, MLR = M[np.ix_(L, L)], M[np.ix_(R, R)], M[np.ix_(L, R)]
    rho.append(la.norm(whiten(ML) @ MLR @ whiten(MR), 2))
rho = np.array(rho)
CL, CR = whiten(F.K0[np.ix_(L, L)]), whiten(F.K0[np.ix_(R, R)])
empC = np.mean([np.sum(np.abs(CL.conj().T @ P[np.ix_(L, R)] @ CR)**2) for P in F.Ps])
piL = min(la.eigvalsh((M - P)[np.ix_(L, L)], F.K0[np.ix_(L, L)])[0] for M, P in zip(F.M0, F.Ps))
print(f"  coupling rho between the halves: median {np.median(rho):.4f}, max {rho.max():.4f}; slack 1 - rho median {1-np.median(rho):.4f}")
print(f"  coupling's prime part (Frobenius, relative to a half's pressure^2): empirical {empC/piL**2:.3f}, PROVABLE {mv_block(CL, CR, L, R)/piL**2:.3f}")
