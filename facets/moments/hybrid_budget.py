"""Hybrid budget (2026-12-14, Jason Viera Sr.: "let's try this one first" -- the hybrid of the preprint, Section 4).
How many zeros may sit off the line, and how far, before they eat the gain from going past the wall?

Model (Montgomery's count with complex shifts, normalised units, mean spacing 1):
  sum over all pairs Re r(rho - rho') = N int F r^  <=  N C(A)       (F >= 0 past 1 is unconditional, BGSTB Lemma 3)
  A share eps of zeros sits off the line at offset v = delta log T / 2pi (in pairs rho, 1 - conj rho, same height).
  Lower bound for the left side:
    on-line ordinates: sum m^2 (as Montgomery)
    each off-line PAIR at one height: 2 + 2 R(v),  R(v) = Re r(-i v) / r(0)  (the pair's cross term, shift 2 delta?
       no: rho - (1 - conj rho) = 2 delta real, i.e. imaginary shift 2v in r's argument; see note below)
    minus the negative off-diagonal mass: each off-line zero against its on-line neighbours at shift v,
       2 D(v) per zero, D(v) = int (Re r(u - i v))_- du  (partner density 1, no repulsion)
  => simple-on-line share >= 2 - C(A) - eps P(v),   P(v) = 1 - R2(v) + 2 D(v),  R2 = R at shift 2v.
Note: in r(u - i v) a REAL difference 2 delta between rho and 1 - conj rho enters as u-shift 0 and v-shift 2v
(x^(rho - rho') = T^(alpha 2 delta)), so the partner term is Re r(-2 i v).
Outputs: P(v) per kernel; the largest eps at each v that keeps the share above the record 0.6735; and the growth rate of
P(v), to compare with what zero-density theorems give (Selberg: share beyond offset v <~ K exp(-pi v / 2)).
Usage: python3 hybrid_budget.py   (writes hybrid_budget.json)"""
import json, numpy as np
from complex_shift import optimum, re_r

RECORD = 0.67353
us = np.linspace(0, 12, 4801); du = us[1] - us[0]
vs = [0.02, 0.05, 0.1, 0.159, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5]
out = []
for A in (1.0, 1.5, 2.0):
    share, al, wa, rhat = optimum(A); r0 = re_r(al, wa, rhat, 0, 0)
    C = 2 - share
    print(f"A = {A}: share {share:.5f} (C = {C:.5f}); margin over record {share - RECORD:+.5f}", flush=True)
    rows = []
    for v in vs:
        vals = np.array([re_r(al, wa, rhat, u, v) for u in us])/r0
        D = 2*np.sum(np.minimum(vals, 0))*du                        # both signs of u
        R2 = re_r(al, wa, rhat, 0, 2*v)/r0
        P = 1 - R2 + 2*D
        eps_max = (share - RECORD)/P if P > 0 else float('inf')
        rows.append(dict(v=v, D=float(-D), R2=float(R2), P=float(P), eps_max=eps_max))
        print(f"   v = {v:5.3f}: neg. mass D = {-D:9.4f}  partner R(2v) = {R2:10.3f}  penalty P = {P:+10.3f}  "
              f"max share off-line at this v: {'any' if P <= 0 else f'{eps_max:.2e}'}", flush=True)
    # growth rate of the negative mass for large v (log slope)
    big = [x for x in rows if x['v'] >= 0.8]
    slope = np.polyfit([x['v'] for x in big], np.log([x['D'] for x in big]), 1)[0]
    print(f"   negative mass grows like exp({slope:.2f} v) for v >= 0.8  (Selberg density decays like exp(-1.57 v))", flush=True)
    out.append(dict(A=A, share=share, rows=rows, growth=float(slope)))
json.dump(out, open('hybrid_budget.json', 'w'), indent=1)
