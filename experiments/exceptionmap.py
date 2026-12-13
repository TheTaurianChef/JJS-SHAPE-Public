"""How often the obstruction's exceptional zero arrangements occur. Zeros 400-4000 (3,272), gaps normalised by the local
mean gap 2 pi / log(gamma / 2 pi). A random height lands in a gap with probability proportional to its length.
 wide gaps (heights inside a gap > 1.5 or > 2 mean gaps) and close pairs (gap < 0.4 or < 0.3), compared with the
 GUE (Wigner surmise) prediction p(s) = (32/pi^2) s^2 exp(-4 s^2/pi); and how this changes from 400-1000 to 3000-4000.
Usage: python3 exceptionmap.py"""
import json, math, numpy as np
from scipy.integrate import quad
z = np.sort(np.array(json.load(open('../visuals/zeros_400_4000.json')), float))
s = np.diff(z)*np.log(((z[1:] + z[:-1])/2)/(2*math.pi))/(2*math.pi)
p = lambda x: 32/math.pi**2*x**2*math.exp(-4*x**2/math.pi)
def gue_len(a, b): return quad(lambda x: x*p(x), a, b)[0]      # length-weighted share (mean of s is 1)
def gue_cnt(a, b): return quad(p, a, b)[0]
print(f"{len(z)} zeros, {len(s)} gaps; mean normalised gap {s.mean():.3f}")
print(f"  {'arrangement':38s} {'share of gaps':>13} {'GUE':>6} {'share of heights':>17} {'GUE':>6}")
for name, a, b in (("wide gap, > 1.5 mean gaps", 1.5, 9), ("very wide gap, > 2 mean gaps", 2.0, 9), ("close pair, < 0.4 mean gaps", 0, 0.4), ("very close pair, < 0.3 mean gaps", 0, 0.3)):
    m = (s > a) & (s < b); print(f"  {name:38s} {m.mean()*100:12.2f}% {gue_cnt(a,b)*100:5.2f}% {s[m].sum()/s.sum()*100:16.2f}% {gue_len(a,b)*100:5.2f}%")
for lo, hi in ((400, 1000), (1000, 2000), (2000, 3000), (3000, 4000)):
    m = (z[1:] > lo) & (z[1:] <= hi); ss = s[m]
    print(f"  heights {lo}-{hi}: inside gaps > 1.5: {ss[ss > 1.5].sum()/ss.sum()*100:.1f}% of heights; close pairs < 0.4: {np.mean(ss < 0.4)*100:.1f}% of gaps; largest gap {ss.max():.2f}, smallest {ss.min():.3f}")
