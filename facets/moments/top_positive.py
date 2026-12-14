"""Kernel with a positive top (2026-12-14, Jason Viera Sr.: "Yes" to the test).
Far-out zeros magnify the top of r^'s range; the pair's own term R(w) = int r^ cosh(2 pi alpha w) must stay >= 0 for every
offset w, so r^ must be >= 0 at the top of its support. Design: r >= 0 (r^ = autocorrelation, support [-A, A]),
r^ <= 0 on (1, a) (dropped: F >= 0 there, unconditional), r^ >= 0 on [a, A] (costs: needs an UPPER bound F <= M there),
R(w) >= 0 for w on [0, 8] (normalised by cosh(2 pi A w)).
Objective: int_{|alpha|<=1} F r^ + M int_{a<|alpha|<=A} r^, F = delta + |alpha|.  Share = 2 - objective.
M = 1 is Montgomery's conjecture (F -> 1); M = 2, 3 are cruder bounds. Also re-runs the far-zero rates.
Usage: python3 top_positive.py  (writes top_positive.json)"""
import json, numpy as np, cvxpy as cp
from beyond_edge import mats

def solve(A, a, M, nb=28, ws=np.linspace(0, 8, 81)):
    na = int(160*A) + 1
    al = np.linspace(0, A, na); h = al[1]-al[0]; wa = np.full(na, h); wa[0] = wa[-1] = h/2
    Ms, Mm = mats(A, nb, al); obj = Ms[0].copy()
    for i, x in enumerate(al):
        if x <= 1 + 1e-12: obj += 2*x*wa[i]*Ms[i]
        elif x >= a - 1e-12: obj += 2*M*wa[i]*Ms[i]
    X = cp.Variable((nb, nb), PSD=True)
    cons = [cp.trace(Mm@X) == 1]
    cons += [cp.trace(Ms[i]@X) <= 0 for i, x in enumerate(al) if 1 + 1e-12 < x < a - 1e-12]
    cons += [cp.trace(Ms[i]@X) >= 0 for i, x in enumerate(al) if x >= a - 1e-12]
    for w in ws:
        Rw = sum(2*wa[i]*np.cosh(2*np.pi*x*w)/np.cosh(2*np.pi*A*w)*Ms[i] for i, x in enumerate(al))
        cons.append(cp.trace(Rw@X) >= 0)
    pr = cp.Problem(cp.Minimize(cp.trace(obj@X)), cons); pr.solve(solver=cp.CLARABEL)
    rhat = np.array([np.trace(Mi@X.value) for Mi in Ms])
    return 2 - pr.value, al, wa, rhat

def re_r(al, wa, rhat, u, v):
    return 2*np.sum(wa*rhat*np.cos(2*np.pi*al*u)*np.cosh(2*np.pi*al*v))

if __name__ == "__main__":
    us = np.linspace(0, 12, 1201); du = us[1]-us[0]; out = []
    print("baseline: Montgomery-Taylor 0.6725, record 0.6735; dip-at-top optimum 0.678 (A=1.5), 0.681 (A=2)", flush=True)
    for A in (1.5, 2.0):
        for a in (1.2, 1.35, 1.5 if A == 2.0 else 1.45):
            for M in (1.0, 2.0, 3.0):
                share, al, wa, rhat = solve(A, a, M)
                r0 = re_r(al, wa, rhat, 0, 0)
                vs = np.array([2.0, 3.0])
                D = [-2*np.sum(np.minimum([re_r(al, wa, rhat, u, v)/r0 for u in us], 0))*du for v in vs]
                R = [re_r(al, wa, rhat, 0, 2*v)/r0 for v in vs]
                kD = np.log(D[1]/D[0])/(2*np.pi); kR = np.log(abs(R[1]/R[0]))/(2*np.pi)
                print(f"A = {A}, dip on (1, {a}), F <= {M:.0f} past {a}: share {share:.5f}; far zeros: damage e^({kD:.2f} b), "
                      f"own term {'+' if R[1] > 0 else '-'} e^({kR:.2f} b)", flush=True)
                out.append(dict(A=A, a=a, M=M, share=share, kD=float(kD), kR=float(kR), own_sign=int(np.sign(R[1]))))
    json.dump(out, open('top_positive.json', 'w'), indent=1)
