"""Far-zero rates (2026-12-14, Jason Viera Sr.: "figure out how to handle those far out zeros").
Zeros at offset b / log T (b = 2 pi v). Damage per far zero grows like exp(k b); zero-density theorems give
share beyond b <~ K exp(-c b) with c < 1 (Jutila, proved), c < 8/7 (Conrey, announced), c = 1/4 (Selberg).
Need c > k. Measures k for: neighbour damage D(v) and the pair's own term R(2v) (sign and rate), per kernel."""
import json, numpy as np
from complex_shift import optimum, re_r
us = np.linspace(0, 12, 2401); du = us[1]-us[0]
out = []
for A in (1.0, 1.5, 2.0):
    share, al, wa, rhat = optimum(A); r0 = re_r(al, wa, rhat, 0, 0)
    vs = np.array([2.0, 2.5, 3.0, 3.5])
    D = np.array([-2*np.sum(np.minimum([re_r(al, wa, rhat, u, v)/r0 for u in us], 0))*du for v in vs])
    R = np.array([re_r(al, wa, rhat, 0, 2*v)/r0 for v in vs])
    kD = np.polyfit(2*np.pi*vs, np.log(D), 1)[0]
    kR = np.polyfit(2*np.pi*vs, np.log(np.abs(R)), 1)[0]
    print(f"A = {A}: share {share:.4f}; neighbour damage ~ exp({kD:.2f} b); own-pair term sign "
          f"{'+' if R[-1] > 0 else '-'} ~ exp({kR:.2f} b)", flush=True)
    out.append(dict(A=A, share=share, kD=float(kD), kR=float(kR), R_sign=int(np.sign(R[-1]))))
json.dump(out, open('far_rates.json', 'w'), indent=1)
