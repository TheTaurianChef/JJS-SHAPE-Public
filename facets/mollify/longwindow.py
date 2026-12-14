"""Hail Mary (Jason Viera Sr.): stretch the window so the primes separate. Fixed fins: the Montgomery-Vaughan bill
sum_f |c_f|^2 (1 + 3 pi/(H delta_f)) depends only on the window length H, not where it sits. The close prime powers
(spacing down to 1.2e-4) cost most at H = 300; as H grows the bill falls to the Parseval value sum_f |c_f|^2.
Cost = bill / room^2 (room 5.16 in every window checked, 1100-3400). Usage: python3 longwindow.py"""
import json, math, numpy as np, scipy.linalg as la
from diet import Facet
st = json.load(open('nine_state.json')); f = Facet(np.asarray(st['tiles'][st['history'][-1][0]]))
An = np.moveaxis(f.A, 2, 0); Bn = np.moveaxis(f.B, 2, 0); WT = f.WT[:, None, None]
C = np.concatenate([-WT*(An + np.conj(np.swapaxes(Bn, 1, 2)))/2, -WT*(Bn + np.conj(np.swapaxes(An, 1, 2)))/2])
fr = np.concatenate([f.LN, -f.LN]); s_ = np.sort(fr); d = np.full(len(s_), np.inf); g = np.diff(s_)
d[1:] = np.minimum(d[1:], g); d[:-1] = np.minimum(d[:-1], g); dd = np.empty(len(fr)); dd[np.argsort(fr)] = d
M0 = [f.form(T) for T in np.linspace(1100, 1400, 120)]
vs = [la.eigh(M, f.K)[1][:, 0] for M in M0]
Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ f.K @ v).real for v in vs)/len(vs); w, V = la.eigh(f.K @ Pr @ f.K, f.K); V = V[:, np.argsort(w)[::-1]]
sets = {'old fins': V[:, :4], 'first low-bound (deaf-ish)': np.load('lowbound_fins.npy')[2]}
for lam, W in zip((30, 100, 300), np.load('lowbound2_fins.npy')): sets[f'new fins, push {lam}'] = W
room = 5.16; Hs = (300, 3000, 30000, 300000, math.inf)
print("cost = MV bill / room^2 for window length H:", ", ".join(str(h) for h in Hs))
out = {}
for k, W in sets.items():
    c2 = np.sum(np.abs(np.einsum('ki,nkl,lj->nij', W.conj(), C, W))**2, axis=(1, 2))
    r = [np.sum(c2*(1 + (0 if H == math.inf else 3*math.pi/(H*dd))))/room**2 for H in Hs]; out[k] = r
    print(f"  {k:28s} " + "  ".join(f"{x:7.2f}" for x in r))
json.dump(out, open('longwindow.json', 'w'), indent=1)
