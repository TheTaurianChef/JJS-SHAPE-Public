"""Track each spot where the trade-off constant does not hold. Per height and design (weakest direction): slack, delta*,
C = slack/delta*^2. 'Holds' = C within the band [2, 15]. For the others (C outside the band, or not heard by delta 0.6),
record the height, the zero gap containing it (in mean gaps), the distance to the nearest zero, and the second-smallest
eigenvalue gap (is the weak direction nearly tied with the next one?).
Usage: python3 exceptions.py"""
import math, numpy as np, scipy.linalg as la
from diet import Facet
from constant import dstar
rng = np.random.default_rng(8); Ts = rng.uniform(1100, 1400, 30)
import json; z = np.sort(np.array(json.load(open('../../visuals/zeros_400_4000.json')), float)); gap = 2*math.pi/math.log(1250/(2*math.pi))
allS, allD, out = [], [], []
for sp, rf in ((0.6, 1.16), (0.8, 1.10), (1.0, 1.16), (1.2, 1.16), (0.8, 1.45), (1.0, 1.45)):
    n = 2
    while (n - 1)*sp + 2 < rf*math.log(1000): n += 1
    fac = Facet(sp*np.arange(n))
    for T in Ts:
        M = fac.form(T); w, V = la.eigh(M, fac.K); v = V[:, 0]; qK = (np.conj(v) @ fac.K @ v).real
        room = w[0]; pres = room - (np.conj(v) @ fac.P(T) @ v).real/qK; d = dstar(fac, v, T)
        k = np.searchsorted(z, T); g = (z[k] - z[k-1])/gap; dn = min(T - z[k-1], z[k] - T)/gap; tie = (w[1] - w[0])/pres
        if d is None: out.append((sp, n, T, 'not heard', room/pres, None, g, dn, tie)); continue
        C = (room/pres)/d**2; allS.append(room/pres); allD.append(d)
        if not (2 <= C <= 15): out.append((sp, n, T, 'C=%.1f' % C, room/pres, d, g, dn, tie))
allS, allD = np.array(allS), np.array(allD)
print(f"pooled over 6 designs: {len(allS)} heard heights; log-log slope of slack against delta* = {np.polyfit(np.log(allD), np.log(allS), 1)[0]:.2f}")
print(f"C within [2, 15] at {np.mean((allS/allD**2 >= 2) & (allS/allD**2 <= 15))*100:.0f}% of heard heights; exceptions listed ({len(out)} of {6*len(Ts)}):")
print(f"  {'spacing':>7} {'bumps':>5} {'height':>8} {'what':>10} {'slack':>9} {'delta*':>7} {'gap at T':>8} {'to zero':>7} {'tie with next dir.':>18}")
for sp, n, T, what, s, d, g, dn, tie in sorted(out, key=lambda r: (r[3] != 'not heard', r[0])):
    print(f"  {sp:7.1f} {n:5d} {T:8.2f} {what:>10} {s*100:8.4f}% {('%.3f' % d) if d else '  -  ':>7} {g:8.2f} {dn:7.2f} {tie:18.4f}")
ok = [r for r in out]
gs_out = np.array([r[6] for r in out]); dn_out = np.array([r[7] for r in out])
print(f"exceptions: gap at T median {np.median(gs_out):.2f} (all heights about 1.5 in a length-weighted sample); distance to nearest zero median {np.median(dn_out):.2f}")
