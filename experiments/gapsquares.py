"""The square of the gaps (idea from Jason Viera Jr. via Jason Viera Sr.).
 1. prime gaps: S(x) = sum_{p_{n+1} <= x} (p_{n+1} - p_n)^2, against x log x (random-model expectation about 2 x log x);
    under RH, Selberg: S(x) << x log^3 x; unconditionally only about x^{23/18} is known (Heath-Brown).
 2. zero gaps: does the dense facet's room follow the squared gaps of the zeros near each height?
Usage: python3 gapsquares.py"""
import sys, os, math, numpy as np
from scipy.stats import spearmanr
X = 10**7
sv = np.ones(X + 1, bool); sv[:2] = False
for p in range(2, int(X**.5) + 1):
    if sv[p]: sv[p*p::p] = False
ps = np.nonzero(sv)[0]; g = np.diff(ps); cs = np.cumsum(g.astype(float)**2)
print("1. sum of squared prime gaps up to x:")
for x in (10**4, 10**5, 10**6, 10**7):
    i = np.searchsorted(ps[1:], x, 'right') - 1; S = cs[i]
    print(f"   x = {x:>10,}: S = {S:14,.0f}   S / (x log x) = {S/(x*math.log(x)):.3f}   S / (x log^3 x) = {S/(x*math.log(x)**3):.4f}   largest gap so far {g[:i+1].max()}")
del sv
sys.argv = [sys.argv[0], '1000', '1500', '0.8', '300']; sys.path.insert(0, os.path.abspath('../facets/fixeddir'))
os.chdir('../facets/fixeddir'); import fixeddir as F, scipy.linalg as la
rooms = np.array([la.eigvalsh(M, F.K0)[0] for M in F.M0]); gap = 2*math.pi/math.log(np.mean(F.Ts)/(2*math.pi))
gT, sq8, near = [], [], []
for T in F.Ts:
    z = np.sort(F.gam_all); k = np.searchsorted(z, T); gT.append(((z[k] - z[k-1])/gap)**2)
    nz = np.sort(z[np.argsort(np.abs(z - T))[:8]]); sq8.append(np.mean((np.diff(nz)/gap)**2)); near.append((np.min(np.abs(z - T))/gap)**2)
print("2. the dense facet's room (T 1000-1500, 300 heights) against squared zero gaps (in mean gaps):")
for name, v in (("squared gap containing T", gT), ("mean squared gap, 8 nearest zeros", sq8), ("squared distance to nearest zero", near)):
    v = np.array(v); r = spearmanr(rooms, v).correlation
    print(f"   {name:36s} Spearman with room {r:+.2f}   (mean {v.mean():.2f})")
q = np.array(gT); top = rooms[q >= np.percentile(q, 75)]; bot = rooms[q <= np.percentile(q, 25)]
print(f"   room when the gap containing T is in its widest quarter: median {np.median(top):.2e}; narrowest quarter: {np.median(bot):.2e}")
