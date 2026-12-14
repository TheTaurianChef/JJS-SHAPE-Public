"""Complex-shift test for the "wall as a prime" lead, step (a) (2026-12-14, Jason Viera Sr.: "Yes" to the test).
Without RH, BGSTB (arXiv:2306.04799) evaluate the pair kernel at complex shifts: x^(rho - rho') with x = T^alpha gives
    r(u - i v),  u = (gamma - gamma') log T / 2pi,  v = (beta - beta') log T / 2pi,
and for even r^:   Re r(u - i v) = int r^(alpha) cos(2 pi alpha u) cosh(2 pi alpha v) d alpha.
Montgomery's count drops the off-diagonal pairs, so it needs Re r(u - i v) >= 0 for every pair that occurs.
BGSTB's thin box |beta - 1/2| < 1/(2 log T) gives |v| <= 1/(2 pi) = 0.159 (their Lemma 7 needs Re K > 0 there).
The CGdL optimum has r^ < 0 past alpha = 1, and cosh(2 pi alpha v) amplifies exactly that negative tail.
Test: min over u of Re r(u - i v) / r(0) for v from 0 up, for the edge-only optimum (A = 1, Montgomery-Taylor) and the
F >= 0 optima (A = 1.5, 2). Note: BGSTB's extra weight w(u) = 4/(4 - u^2) is left out (it only rescales far pairs).
Usage: python3 complex_shift.py   (writes complex_shift.json)"""
import json, numpy as np, cvxpy as cp
from beyond_edge import mats

def optimum(A, nb=28):
    na = int(160*A) + 1
    al = np.linspace(0, A, na); h = al[1]-al[0]; wa = np.full(na, h); wa[0] = wa[-1] = h/2
    Ms, Mm = mats(A, nb, al); obj = Ms[0].copy()
    for i, a in enumerate(al):
        if a <= 1 + 1e-12: obj += 2*a*wa[i]*Ms[i]
    X = cp.Variable((nb, nb), PSD=True)
    cons = [cp.trace(Mm@X) == 1] + [cp.trace(Ms[i]@X) <= 0 for i, a in enumerate(al) if a > 1 + 1e-12]
    pr = cp.Problem(cp.Minimize(cp.trace(obj@X)), cons); pr.solve(solver=cp.CLARABEL)
    rhat = np.array([np.trace(M@X.value) for M in Ms])             # r^(alpha) on [0, A], even
    return 2 - pr.value, al, wa, rhat

def re_r(al, wa, rhat, u, v):                                       # Re r(u - iv) = 2 int_0^A r^ cos cosh
    return 2*np.sum(wa*rhat*np.cos(2*np.pi*al*u)*np.cosh(2*np.pi*al*v))

if __name__ == "__main__":
    us = np.linspace(0, 12, 2401); vs = [0, 0.05, 0.1, 1/(2*np.pi), 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
    out = []
    for A in (1.0, 1.5, 2.0):
        share, al, wa, rhat = optimum(A)
        r0 = re_r(al, wa, rhat, 0, 0)
        neg = 2*np.sum(wa*np.minimum(rhat, 0))
        print(f"A = {A}: share {share:.5f}; r(0) = {r0:.4f}; negative mass of r^ past the edge {neg:.4f}", flush=True)
        rows = []
        for v in vs:
            vals = np.array([re_r(al, wa, rhat, u, v) for u in us])/r0
            k = np.argmin(vals); rows.append(dict(v=v, min=float(vals[k]), at_u=float(us[k]), diag=float(vals[0])))
            print(f"   v = {v:5.3f}: min_u Re r / r(0) = {vals[k]:+.4f} at u = {us[k]:.2f}   (u = 0: {vals[0]:.3f})", flush=True)
        # first v where it goes negative
        vfine = np.linspace(0, 1.5, 301); first = None
        for v in vfine:
            if min(re_r(al, wa, rhat, u, v) for u in us[::4]) < -1e-6: first = float(v); break
        print(f"   first v with Re r < 0 somewhere: {first}", flush=True)
        out.append(dict(A=A, share=share, neg_mass=float(neg), rows=rows, first_negative_v=first))
    json.dump(out, open('complex_shift.json', 'w'), indent=1)
