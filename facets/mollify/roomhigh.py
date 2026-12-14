"""Check the room high up (Jason Viera Sr.: "Check the first one"). The window of 30,000 needs heights >= 30,000, but the
room (5.16) had only been checked for 1100-3400. Zeros at these heights come from Hardy's wave (Riemann-Siegel with the
first correction, the same code that found all 321 zeros near 1,250 to 3.5e-5), counted against the Riemann-von Mangoldt
formula. Room = min over heights of lambda_min of W^*(form - prime part)W, the same definition as before.
Hearing at 0.2 / 0.3 is measured too. Usage: python3 roomhigh.py"""
import json, math, numpy as np, scipy.linalg as la
import diet
from diet import Facet
from hardysteer import zeros_from_Z, th
st = json.load(open('nine_state.json')); f = Facet(np.asarray(st['tiles'][st['history'][-1][0]]))
M0 = [f.form(T) for T in np.linspace(1100, 1400, 120)]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
fins = {'old fins': V[:, :4], 'long-window fins (medium push)': np.load('lowbound2_fins_H30000.npy')[1]}
NRvM = lambda t: th(t)/np.pi + 1
lmin = lambda W, M: np.linalg.eigvalsh(W.conj().T @ M @ W)[0]
rng = np.random.default_rng(5); out = {}
for lo in (1100, 30000, 100000, 300000):
    hi = lo + 300; gz = zeros_from_Z(lo - 45, hi + 45); expect = NRvM(hi + 45) - NRvM(lo - 45)
    diet.gam_all = gz; Ts = np.sort(rng.uniform(lo, hi, 40))
    D = [f.form(T) - f.P(T) for T in Ts]; H2 = [f.form(T, 0.2) for T in Ts]; H3 = [f.form(T, 0.3) for T in Ts]
    print(f"heights {lo}-{hi}: zeros found {len(gz)} (smooth count {expect:.1f})", flush=True)
    for k, W in fins.items():
        rm = [lmin(W, M) for M in D]
        h2 = np.mean([lmin(W, M) < 0 for M in H2]); h3 = np.mean([lmin(W, M) < 0 for M in H3])
        out.setdefault(k, {})[lo] = dict(room_min=min(rm), room_median=float(np.median(rm)), hears02=h2, hears03=h3)
        print(f"  {k}: room min {min(rm):.3f}, median {np.median(rm):.3f} | hears 0.2 / 0.3 off: {h2:.0%} / {h3:.0%}", flush=True)
json.dump(out, open('roomhigh.json', 'w'), indent=1)
