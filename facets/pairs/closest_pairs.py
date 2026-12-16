"""Closest zero pairs as height climbs (2026-12-15, Jason Viera Sr.: "our job is to figure out what's keeping them there";
the danger spots are the closest pairs, where a pair could collide and leave the line under the backward heat flow).
Zeros 401.8-3999.5 (visuals/zeros_400_4000.json, 3,272 zeros). Gaps normalised by the local mean spacing
2 pi / log(t/2pi). Measured: share of gaps below s for small s against the GUE law (about (pi^2/9) s^3 for small s:
cubic repulsion) and Poisson (s); the smallest gaps per height band; the closest pairs (Lehmer-type).
Usage: python3 closest_pairs.py"""
import json, math, numpy as np
from scipy.integrate import quad
g = np.array(json.load(open('../../visuals/zeros_400_4000.json')))
mid = (g[1:] + g[:-1])/2; s = np.diff(g)*np.log(mid/(2*math.pi))/(2*math.pi)
gue = lambda x: 32/math.pi**2*x*x*math.exp(-4*x*x/math.pi)            # Wigner surmise (beta = 2)
cdf = lambda a: quad(gue, 0, a)[0]
out = {}
print(f"{len(s)} normalised gaps, mean {s.mean():.3f}")
print("  s     share of gaps < s   GUE (surmise)   Poisson")
for a in (0.1, 0.2, 0.3, 0.5, 1.0):
    out[a] = dict(data=float(np.mean(s < a)), gue=cdf(a), poisson=1 - math.exp(-a))
    print(f"  {a:3.1f}   {np.mean(s < a):.4f}             {cdf(a):.4f}          {1 - math.exp(-a):.4f}")
print("\nsmallest normalised gap by height band:")
for lo, hi in ((400, 1300), (1300, 2200), (2200, 3100), (3100, 4000)):
    m = (mid >= lo) & (mid < hi); i = np.argmin(np.where(m, s, 9))
    print(f"  {lo}-{hi}: {s[i]:.3f} at t = {mid[i]:.2f}  ({int(m.sum())} gaps; expected smallest under GUE ~ {(9/(math.pi**2*m.sum()))**(1/3):.3f})")
o = np.argsort(s)[:6]
print("\nclosest pairs (Lehmer-type): " + "; ".join(f"t {g[i]:.3f} & {g[i+1]:.3f}, gap {s[i]:.3f}" for i in o))
out['closest'] = [[float(g[i]), float(g[i+1]), float(s[i])] for i in o]
json.dump(out, open('closest_pairs.json', 'w'), indent=1, default=str)
