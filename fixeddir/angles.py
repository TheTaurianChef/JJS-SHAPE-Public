"""All angles at once on the worst-direction bound (dense facet, dephased basis, whitened by the Gram matrix).
X(T) = C^* P(T) C, C = K^{-1/2}: the prime part as a Hermitian matrix Dirichlet polynomial; pressure pi_min.
 1. size vs worst direction (empirical): E ||X||_F^2, E ||X||_op^2, E (tr X^4)^{1/2}, each / pi_min^2
 2. PROVABLE 4th moment: E ||X||_op^2 <= (E tr X^4)^{1/2}, E tr X^4 = E ||X^2||_F^2, each entry of X^2 a Dirichlet
    polynomial of length ~N^2 (frequencies +-log n +- log m, equal ones merged); Montgomery-Vaughan on each
 3. pruning the wobble net by zero repulsion: knots whose adjacent roots are closer than g * mean gap are dropped;
    slack 1 - E Y and one-sided share for g = 0, 0.3, 0.5
 4. a one-sided bound from provable inputs only: Cantelli with mean 0 for one knot (sigma^2 from MV) and, for the net,
    the share if E sup were known exactly
Usage: python3 angles.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
n = F.n; e, U = la.eigh(F.K0); C = U @ np.diag(e**-.5) @ U.conj().T; H = F.Thi - F.Tlo
pis = [la.eigvalsh(M0 - P, F.K0)[0] for M0, P in zip(F.M0, F.Ps)]; pim = min(pis)
Xs = [C.conj().T @ P @ C for P in F.Ps]
fro = np.mean([np.sum(np.abs(X)**2) for X in Xs]); op = np.mean([la.norm(X, 2)**2 for X in Xs])
t4 = np.mean([np.real(np.trace(X @ X @ X @ X)) for X in Xs])
print(f"T in [{F.Tlo:g},{F.Thi:g}], n = {n}, spacing {F.sp}, pi_min {pim:.3f}")
print(f" 1. empirical: Frobenius {fro/pim**2:.3f}  |  worst direction (op norm) {op/pim**2:.3f}  |  (tr X^4)^1/2 {math.sqrt(t4)/pim**2:.3f}")
# 2. provable 4th moment
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0); w = F.WT
alpha = -0.5*w[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1))))
a = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C)                    # coefficient of n^{iT}
G = np.concatenate([a, np.conj(np.transpose(a, (0, 2, 1)))]); fr = np.concatenate([F.LN, -F.LN])
S = (fr[:, None] + fr[None, :]).ravel(); key = np.round(S, 9); uk, inv = np.unique(key, return_inverse=True)
d = np.full(len(uk), np.inf); d[1:] = np.minimum(d[1:], np.diff(uk)); d[:-1] = np.minimum(d[:-1], np.diff(uk))
wmv = 1 + 3*math.pi/(H*np.maximum(d, 1e-300))
tot = 0.0; tot_mean = 0.0
for r in range(n):
    for s in range(n):
        Rm = (G[:, r, :] @ G[:, :, s].T).ravel(); c = np.zeros(len(uk), complex); np.add.at(c, inv, Rm)
        tot += np.sum(np.abs(c)**2*wmv); tot_mean += np.sum(np.abs(c)**2)
print(f" 2. PROVABLE (E tr X^4)^1/2 / pi^2 via MV: {math.sqrt(tot)/pim**2:.3f}   (diagonal terms alone, i.e. no MV loss: {math.sqrt(tot_mean)/pim**2:.3f};"
      f" distinct frequencies {len(uk)}, closest {d.min():.2e} vs 1/H {1/H:.1e})")
# 3. pruning
Tm = (F.Tlo + F.Thi)/2; Dl = F.sp*2*math.pi/math.log(Tm/(2*math.pi)); M, aa, J = 16, 0.5, 9; n1 = n - 1; jj = np.arange(n1) - (n1 - 1)/2
def vec(ang):
    v = np.conj(np.poly(np.exp(1j*np.asarray(ang)))[::-1]); return v/math.sqrt((np.conj(v) @ F.K0 @ v).real)
rng = np.random.default_rng(5); Sm = 20000
th0 = rng.integers(0, M, Sm)*(Dl/M) - Dl/2; lev = (rng.integers(0, J, (Sm, n1)) - (J - 1)/2)*(2*aa*Dl/(J - 1))
angs = th0[:, None] + jj[None, :]*Dl + lev; gaps = np.diff(np.sort(angs, 1), axis=1).min(1)/Dl
V = np.array([vec(x) for x in angs]); P = np.array(F.Ps); M0 = np.array(F.M0)
pv = np.einsum('sk,tkl,sl->st', np.conj(V), P, V).real; pk = np.einsum('sk,tkl,sl->st', np.conj(V), M0, V).real - pv; Rr = -pv/pk
real_gaps = []
for T in F.Ts:
    g = F.gam_all[np.abs(F.gam_all - T) < 40]; near = np.sort(g[np.argsort(np.abs(T - g))[:n1]]); real_gaps.append(np.diff(near).min()*F.sp/Dl)
print(f" 3. pruning (real zeros: smallest adjacent gap among the {n1} nearest is >= {np.min(real_gaps):.2f} x mean gap; 5th pct {np.percentile(real_gaps,5):.2f})")
for g in (0.0, 0.3, 0.5):
    keep = gaps >= g; Y = Rr[keep].max(0)
    print(f"    keep knots with gaps >= {g:.1f}: {keep.mean()*100:5.1f}% of knots, slack 1-EY {1-Y.mean():.3f}, one-sided {np.mean(np.clip(Y,0,None)**2):.3f}")
# 4. one-sided from provable inputs
r1 = Rr[0]; sig2 = np.mean(r1**2)
print(f" 4. one knot, Cantelli with mean 0: share {sig2/(sig2+1):.3f} (Markov {sig2:.3f}); net: needs E sup and its spread, which only item 2 bounds")
