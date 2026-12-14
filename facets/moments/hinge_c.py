"""Part C of hinge.py again with a real search (Nelder-Mead from zero barely moved): grid over the first two cosine
coefficients of the window, then a local refinement. Usage: python3 hinge_c.py"""
import json, numpy as np, scipy.optimize as so
import hinge as H
H.shape = lambda c: (lambda s: np.where(np.abs(s) <= 0.5, np.maximum(1 + sum(ci*np.cos(2*np.pi*(i + 1)*s) for i, ci in enumerate(c)), 0.0), 0.0))
res = []
for c1 in (-0.8, -0.5, -0.25, 0.0, 0.25, 0.5, 0.8):
    for c2 in (-0.4, 0.0, 0.4):
        r = H.stats(H.kernel_from(H.shape([c1, c2]))); res.append((r['bound4'], c1, c2, r))
res.sort(key=lambda t: -t[0])
for b, c1, c2, r in res[:5]: print(f"  c1 {c1:+.2f} c2 {c2:+.2f}: R {r['R']:.4f}, 2-moment {r['bound2']:.4f}, 4-moment {b:.4f}", flush=True)
b0, c1, c2, _ = res[0]
f = lambda c: -H.stats(H.kernel_from(H.shape(c)))['bound4']
r = so.minimize(f, [c1, c2], method='Nelder-Mead', options={'maxfev': 40, 'initial_simplex': [[c1, c2], [c1 + 0.15, c2], [c1, c2 + 0.15]]})
fin = H.stats(H.kernel_from(H.shape(r.x)))
print(f"  refined best window (c1 {r.x[0]:+.3f}, c2 {r.x[1]:+.3f}): R {fin['R']:.4f}, 2-moment {fin['bound2']:.4f}, 4-moment {fin['bound4']:.4f}")
json.dump(dict(grid=[(b, c1, c2) for b, c1, c2, _ in res], best=dict(c=list(map(float, r.x)), **fin)), open('hinge_c.json', 'w'), indent=1)
