"""Sharpen the averaging: replace the flat window of heights by a smooth Fejer weight w(t) = (sin(pi(t-T0)/H)/(pi(t-T0)/H))^2,
whose Fourier transform is a triangle cut off at 2 pi / H: no blurring inequality, the weighted average IS the fourth moment.
E_w tr X^4 for the whitened prime part X(t), sampled finely; reported as (E_w tr X^4)^1/2 / pi_min^2, against the flat
Montgomery-Vaughan bound (25.8) and the no-loss diagonal value (2.01). Scales H tied to the zero gap 2 pi / log T.
Usage: python3 sharpen.py T_lo T_hi spacing heights"""
import sys, math, numpy as np, scipy.linalg as la
import fixeddir as F
e, U = la.eigh(F.K0); C = U @ np.diag(e**-.5) @ U.conj().T
pim = min(la.eigvalsh(M0 - P, F.K0)[0] for M0, P in zip(F.M0, F.Ps)); T0 = (F.Tlo + F.Thi)/2; gap = 2*math.pi/math.log(T0/(2*math.pi))
print(f"centre T0 = {T0:g}, pi_min {pim:.3f}, mean zero gap {gap:.3f}")
for H in (500, 50*gap, 10*gap, gap):
    t = np.linspace(T0 - 6*H, T0 + 6*H, 2401); x = (t - T0)/H; w = np.sinc(x)**2
    vals = np.array([np.real(np.trace(np.linalg.matrix_power(C.conj().T @ F.Pd(tt) @ C, 4))) for tt in t])
    m4 = np.sum(w*vals)/np.sum(w)
    print(f"  H = {H:7.2f} ({H/gap:6.1f} zero gaps): sharpened fourth moment (E_w tr X^4)^1/2 / pi^2 = {math.sqrt(m4)/pim**2:.3f}")
