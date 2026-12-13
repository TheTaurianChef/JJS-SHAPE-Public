"""Provable side for the tiles. For each facet layout (8 tiles + even spacing), over T in [1100, 1400] (100 heights):
 pressure floor pi_min = min_T lambda_min(Pi, K);  provable share = Montgomery-Vaughan bound of E||K^-1/2 P K^-1/2||_F^2 / pi_min^2
 (prime part as a Dirichlet polynomial in the dephased frame); the same quantity measured; and the truth over all
 directions, E[lambda_max(-P, Pi)_+^2] (worst downward push, one-sided).
Usage: python3 tileproof.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
Ts = np.linspace(1100, 1400, 100); H = Ts[-1] - Ts[0]
def analyse(x):
    f = Facet(np.asarray(x)); n = len(x); e, U = la.eigh(f.K); C = U @ np.diag(e**-.5) @ U.conj().T
    An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0)
    alpha = -0.5*f.WT[:, None, None]*(An + np.conj(np.transpose(Bn, (0, 2, 1))))
    Xp = np.einsum('ka,nkl,lb->nab', np.conj(C), alpha, C); Xm = np.einsum('ka,nkl,lb->nab', np.conj(C), np.conj(np.transpose(alpha, (0, 2, 1))), C)
    fr = np.concatenate([f.LN, -f.LN]); o = np.argsort(fr); fs = fr[o]; dd = np.full(len(fs), np.inf)
    dd[1:] = np.minimum(dd[1:], np.diff(fs)); dd[:-1] = np.minimum(dd[:-1], np.diff(fs)); w = np.empty(len(fr)); w[o] = 1 + 3*math.pi/(H*dd)
    mv = np.sum(np.abs(Xp)**2*w[:len(f.LN), None, None] + np.abs(Xm)**2*w[len(f.LN):, None, None])
    pis, fro, push = [], [], []
    for T in Ts:
        M = f.form(T); P = f.P(T); Pi = M - P; pis.append(la.eigvalsh(Pi, f.K)[0])
        fro.append(np.sum(np.abs(C.conj().T @ P @ C)**2)); push.append(max(la.eigvalsh(-P, Pi)[-1], 0)**2)
    pim = min(pis); return pim, mv/pim**2, np.mean(fro)/pim**2, np.mean(push), n, x[-1] - x[0] + 2
lib = json.load(open('tiles.json'))
print(f"T in [1100,1400], 100 heights; window H = {H:g} for the mean-value bound")
print(f"  {'facet':22s} {'bumps':>5} {'reach':>6} {'pressure floor':>14} {'PROVABLE share':>15} {'measured (Frobenius)':>21} {'truth, worst direction':>23}")
for name, x in [("even spacing 0.8", list(0.8*np.arange(8)))] + [(f"tile {i+1}", t) for i, t in enumerate(lib)]:
    pim, prov, meas, tru, n, reach = analyse(x)
    print(f"  {name:22s} {n:5d} {reach:6.2f} {pim:14.3f} {prov:15.2f} {meas:21.2f} {tru:23.3f}", flush=True)
