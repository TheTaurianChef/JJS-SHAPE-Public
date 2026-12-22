"""Measure the trade-off constant C = slack / delta*^2 across facet designs and kinds of direction.
slack = room / pressure along the direction; delta* = smallest distance off the line at which the nearest zero, moved
there, is heard (form along the direction < 0), found by bisection on [0.002, 0.6]. Also the log-log slope of slack
against delta* (2 if slack ~ C delta*^2). Directions: the weakest direction at each height, and (one design) a
fixed direction averaged over 16 heights.
Usage: python3 constant.py"""
import math, numpy as np, scipy.linalg as la
from diet import Facet
rng = np.random.default_rng(8); Ts = rng.uniform(1100, 1400, 30)
def dstar(fac, v, T):
    q = lambda d: (np.conj(v) @ fac.form(T, d) @ v).real
    if q(0.6) >= 0: return None
    lo, hi = 0.002, 0.6
    if q(lo) < 0: return lo
    for _ in range(14):
        m = math.sqrt(lo*hi); (hi := m) if q(m) < 0 else (lo := m)
    return hi
def run(name, fac, dirfun):
    S, Dd = [], []
    for T in Ts:
        v = dirfun(fac, T); qK = (np.conj(v) @ fac.K @ v).real; room = (np.conj(v) @ fac.form(T) @ v).real/qK
        pres = room - (np.conj(v) @ fac.P(T) @ v).real/qK; d = dstar(fac, v, T)
        if d is not None and room > 0: S.append(room/pres); Dd.append(d)
    S, Dd = np.array(S), np.array(Dd); C = S/Dd**2
    slope = np.polyfit(np.log(Dd), np.log(S), 1)[0] if len(S) > 4 else float('nan')
    print(f"  {name:44s} heard by 0.6 at {len(S):2d}/30 | slack median {np.median(S)*100:6.3f}% | delta* median {np.median(Dd):.3f} | C = slack/delta*^2 median {np.median(C):6.2f} (IQR {np.percentile(C,25):.2f}-{np.percentile(C,75):.2f}) | slope {slope:.2f}")
weak = lambda fac, T: la.eigh(fac.form(T), fac.K)[1][:, 0]
print("trade-off constant, T 1100-1400, 30 heights per row")
for sp, rf in ((0.6, 1.16), (0.8, 1.10), (1.0, 1.16), (1.2, 1.16), (0.8, 1.45), (1.0, 1.45)):
    n = 2
    while (n - 1)*sp + 2 < rf*math.log(1000): n += 1
    run(f"weakest direction, spacing {sp}, {n} bumps", Facet(sp*np.arange(n)), weak)
fac = Facet(0.8*np.arange(8))
def heavy(fac, T, W=16):
    vs = [weak(fac, t) for t in np.linspace(T - W/2, T + W/2, 17)]
    Pr = sum(np.outer(v, np.conj(v))/(np.conj(v) @ fac.K @ v).real for v in vs)/len(vs); return la.eigh(fac.K @ Pr @ fac.K, fac.K)[1][:, -1]
run("heavy drop W = 16, spacing 0.8, 8 bumps", fac, heavy)
