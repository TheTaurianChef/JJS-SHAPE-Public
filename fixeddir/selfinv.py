"""A provable worst-knot bound: restrict to the self-inversive subspace.
Every knot (and the exact closed-form weak direction) is a polynomial with all roots on the unit circle, hence
self-inversive: c_k = e^{i phi} conj(c_{n-1-k}). The phase does not change v* A v, so all knots lie in the real
n-dimensional subspace W = {c : c_k = conj(c_{n-1-k})}. On W the forms are real symmetric n x n matrices.
Reports (T window, dephased basis):
  hearing over W: lambda_min of the form on W with the nearest zero at 1/2 + delta  (W contains the closed form)
  worst downward push over W, empirical: E_T lambda_max(-P_W, Pi_W)_+^2       (truth for the whole subspace)
  PROVABLE: Frobenius Montgomery-Vaughan bound E ||K_W^-1/2 P_W K_W^-1/2||_F^2 / pi_min^2  (prime side only)
  and the same two numbers for the full space C^n (all directions) for comparison.
Usage: python3 selfinv.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
n = F.n; idx = np.arange(n)
cols = []
for k in range(n // 2):
    e = np.zeros(n, complex); e[k] = 1; e[n-1-k] = 1; cols.append(e)
    e = np.zeros(n, complex); e[k] = 1j; e[n-1-k] = -1j; cols.append(e)
if n % 2: e = np.zeros(n, complex); e[n // 2] = 1; cols.append(e)
Bm = np.array(cols).T                                   # n x n complex; real combinations span W (real dim n)
R = lambda Hm, B: np.real(B.conj().T @ Hm @ B)
KW = R(F.K0, Bm); KF = F.K0
# coefficient of n^{iT} in the Hermitian prime matrix P = (P' + P'^*)/2, P' = -sum w (n^{iT} A_n + n^{-iT} B_n)
An = np.moveaxis(F.A, 2, 0); Bn = np.moveaxis(F.B, 2, 0); w = F.WT
alpha = -0.5*w[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1))))     # coefficient of n^{iT}
f = np.concatenate([F.LN, -F.LN]); o = np.argsort(f); fs = f[o]; dd = np.full(len(fs), np.inf)
dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs)); H = F.Thi - F.Tlo
wmv = np.empty(len(f)); wmv[o] = 1 + 3*math.pi/(H*dd); wp, wm = wmv[:len(F.LN)], wmv[len(F.LN):]
def frob_mv(C, real):
    # entries of X(T) = C^* P C (or its real part on W) as Dirichlet polynomials; MV bound of sum |X_rs|^2
    Xp = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C)          # coefficient of n^{iT} in C^* P C
    if real:   # Re(Z) = (Z + conj Z)/2: coefficient of n^{iT} is (Xp + conj(coefficient of n^{-iT}))/2
        Xm = np.einsum('ka,nkl,lb->nab', np.conj(C), np.conj(np.transpose(alpha, (0, 2, 1))), C)   # coeff of n^{-iT}
        cp = 0.5*(Xp + np.conj(Xm)); return np.sum(2*np.abs(cp)**2*((wp + wm)/2)[:, None, None])
    Xm = np.einsum('ka,nkl,lb->nab', np.conj(C), np.conj(np.transpose(alpha, (0, 2, 1))), C)
    return np.sum(np.abs(Xp)**2*wp[:, None, None] + np.abs(Xm)**2*wm[:, None, None])
def whiten(Kx):
    e, U = la.eigh(Kx); return U @ np.diag(e**-.5) @ U.T.conj()
CW = Bm @ whiten(KW); CF = whiten(KF)
out = {}
for name, B, K, C, real in (("self-inversive W", Bm, KW, CW, True), ("all directions C^n", None, KF, CF, False)):
    red = (lambda Hm: R(Hm, B)) if real else (lambda Hm: Hm)
    pis, push2, fro = [], [], []
    for M0, P in zip(F.M0, F.Ps):
        PW, MW = red(P), red(M0); PiW = MW - PW
        pis.append(la.eigvalsh(PiW, K)[0]); lam = la.eigvalsh(-PW, PiW)[-1]; push2.append(max(lam, 0)**2)
        X = (C.conj().T @ P @ C); X = np.real(X) if real else X; fro.append(np.sum(np.abs(X)**2))
    pim = min(pis)
    heard = {d: np.mean([la.eigvalsh(red(Md), K)[0] < 0 for Md in F.Md[d]]) for d in (0.05, 0.1, 0.2)}
    mvb = frob_mv(C, real)
    print(f"  {name:20s} heard d=.05/.1/.2 {heard[.05]:.2f}/{heard[.1]:.2f}/{heard[.2]:.2f} | worst push share (truth) {np.mean(push2):.3f}"
          f" | Frobenius: empirical {np.mean(fro)/pim**2:.3f}, PROVABLE (MV) {mvb/pim**2:.3f} | min pressure {pim:.2f}")
