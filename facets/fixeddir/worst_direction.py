"""Worst-direction (operator-norm) bounds for the facet's prime fluctuation (2026-12-15, Jason Viera Sr.: "Can we test
that?" after the prime-side profiler found the x3.7 Frobenius leak).
X(T) = C* P(T) C = sum_n (A_n n^{iT} + A_n' n^{-iT}) (whitened, Hermitian, d x d). Pressure pi_min. Shares (divide by pi_min^2):
  Frobenius MV (provable today)           E tr X^2 bound with collision weights
  second-moment floor (provable, MV)       || sum_n (A_n A_n* + A_n' A_n'*) w_n ||: no worst-direction bound can be smaller
  matrix Khintchine (needs independence)   2 e log(2d) x the floor: what a random-phase model guarantees
  truth                                     E ||X||^2 measured (two-sided), and the one-sided worst push
Usage: python3 worst_direction.py T_lo T_hi spacing heights"""
import sys, math, json, numpy as np, scipy.linalg as la
import fixeddir as F
exec(open('selfinv.py').read().split('def frob_mv')[0].split('import fixeddir as F')[1])
def whiten(Kx):
    e, U = la.eigh(Kx); return U @ np.diag(e**-.5) @ U.T.conj()
C = whiten(F.K0); d = C.shape[1]
Ap = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C); Am = np.einsum('ka,nkl,lb->nab', np.conj(C), np.conj(np.transpose(alpha, (0, 2, 1))), C)
frob = np.sum(np.sum(np.abs(Ap)**2, (1, 2))*wp + np.sum(np.abs(Am)**2, (1, 2))*wm)
S = np.einsum('n,nab,ncb->ac', wp, Ap, np.conj(Ap)) + np.einsum('n,nab,ncb->ac', wm, Am, np.conj(Am))
S0 = np.einsum('nab,ncb->ac', Ap, np.conj(Ap)) + np.einsum('nab,ncb->ac', Am, np.conj(Am))
floor = la.eigvalsh((S + S.conj().T)/2)[-1]; floor0 = la.eigvalsh((S0 + S0.conj().T)/2)[-1]
pis, op2, push = [], [], []
for M0, P in zip(F.M0, F.Ps):
    Pi = M0 - P; pis.append(la.eigvalsh(Pi, F.K0)[0]); X = C.conj().T @ P @ C
    op2.append(np.max(np.abs(la.eigvalsh((X + X.conj().T)/2)))**2); push.append(max(la.eigvalsh(-P, Pi)[-1], 0)**2)
p2 = min(pis)**2; kh = 2*math.e*math.log(2*d)
res = dict(d=d, frobenius_MV=frob/p2, floor_MV=floor/p2, floor_mean=floor0/p2, khintchine=kh*floor/p2,
           truth_two_sided=float(np.mean(op2))/p2, truth_one_sided=float(np.mean(push)))
print(f"T {F.Tlo:g}-{F.Thi:g}, facet dimension {d}, pressure {min(pis):.2f}")
print(f"  Frobenius MV (provable today):            {res['frobenius_MV']:.2f}")
print(f"  matrix Khintchine (if primes independent): {res['khintchine']:.2f}   (2e log 2d = {kh:.2f} x floor)")
print(f"  second-moment floor (provable, MV):        {res['floor_MV']:.2f}   (without collision penalty {res['floor_mean']:.2f})")
print(f"  truth: E||X||^2 two-sided {res['truth_two_sided']:.2f}; one-sided worst push {res['truth_one_sided']:.2f}")
json.dump(res, open('worst_direction.json', 'w'), indent=1)
