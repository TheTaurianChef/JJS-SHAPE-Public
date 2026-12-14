"""Trend and tolerance for the chained windows (Jason Viera Sr.: check the trend; "measure the tolerance so that we can
catch the errors and interpret the pattern that creates them").
Trend: does provable cost x log^2(T/2pi) stay level window to window? (room grows like log T, prime bill bounded.)
Tolerance: at each fresh test height, the smallest distance delta* off the line at which the window's fins hear the moved
zero (scan delta = 0.025..0.6, then bisect the first crossing). Misses = heights with delta* > 0.2. Pattern: delta* against
the moved zero's neighbourhood (gaps to its neighbours, in units of the mean spacing; where the test height sits).
Usage: python3 tolerance.py"""
import json, math, numpy as np
import diet
from diet import Facet
from hardysteer import zeros_from_Z
from accelgrow import tile0, span0, merge
hist = json.load(open('chain.json')); FINS = np.load('chain_all_fins.npy')
base = merge((tile0[:, None] + tile0[None, :]).ravel(), 0.45)
print("TREND  window start | provable | room | prime bill (cost x room^2) | cost x log^2(T/2pi) | cost x log(T/2pi)")
tr = []
for h in hist:
    L = math.log(h['T']/(2*math.pi)); b = h['cost']*h['room']**2; tr.append(dict(T=h['T'], cost=h['cost'], room=h['room'], bill=b, cL2=h['cost']*L*L, cL=h['cost']*L))
    print(f"  {h['T']:>9,} | {h['cost']:.3f} | {h['room']:.2f} | {b:6.1f} | {h['cost']*L*L:6.1f} | {h['cost']*L:5.2f}")
rng = np.random.default_rng(2026); rows = []
grid = np.arange(0.025, 0.601, 0.025)
for h, W in zip(hist, FINS):
    T0 = h['T']; f = Facet(base*((math.log(T0) - 2)/span0)/2); L = math.log(T0/(2*math.pi)); sp = 2*math.pi/L
    for spot in (T0, int(1.5*T0), 2*T0 - 300):
        gz = zeros_from_Z(spot - 45, spot + 345); diet.gam_all = gz
        for T in rng.uniform(spot, spot + 300, 30):
            hears = lambda dl: np.linalg.eigvalsh(W.conj().T @ f.form(T, dl) @ W)[0] < 0
            k = next((i for i, dl in enumerate(grid) if hears(dl)), None)
            if k is None: ds = np.inf
            else:
                lo, hi = (grid[k-1] if k else 0.0), grid[k]
                for _ in range(8):
                    m = (lo + hi)/2; lo, hi = (lo, m) if hears(m) else (m, hi)
                ds = hi
            i = int(np.argmin(np.abs(gz - T))); g0 = gz[i]
            rows.append(dict(window=T0, T=float(T), delta=float(ds), dscaled=float(ds*L), offset=float((g0 - T)/sp),
                             gapL=float((g0 - gz[i-1])/sp), gapR=float((gz[i+1] - g0)/sp), where=(spot - T0)/T0))
json.dump(dict(trend=tr, rows=rows), open('tolerance.json', 'w'), indent=1)
R = rows; d = np.array([r['delta'] for r in R]); win = np.array([r['window'] for r in R])
print("\nTOLERANCE  window | median delta* | 90% | worst | misses (delta*>0.2) | median delta* x log(T/2pi)")
for T0 in sorted(set(win)):
    m = win == T0; x = d[m]; L = math.log(T0/(2*math.pi))
    print(f"  {T0:>9,} | {np.median(x):.3f} | {np.quantile(x, 0.9):.3f} | {x.max():.3f} | {np.mean(x > 0.2):4.0%} | {np.median(x)*L:.2f}")
gmin = np.array([min(r['gapL'], r['gapR']) for r in R]); gsum = np.array([r['gapL'] + r['gapR'] for r in R])
off = np.abs([r['offset'] for r in R]); miss = d > 0.2
rk = lambda a: np.argsort(np.argsort(a)).astype(float)
cor = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
print("\nPATTERN (all windows, rank correlation with delta*; gaps in mean spacings)")
print(f"  smaller gap to a neighbour: {cor(gmin, d):+.2f} | both gaps together: {cor(gsum, d):+.2f} | how far the test height is from the zero: {cor(off, d):+.2f}")
print(f"  misses: median smaller gap {np.median(gmin[miss]):.2f}, median both gaps {np.median(gsum[miss]):.2f}  vs hits: {np.median(gmin[~miss]):.2f}, {np.median(gsum[~miss]):.2f}")
for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 9)):
    m = (gmin >= lo) & (gmin < hi)
    if m.sum(): print(f"  smaller gap {lo}-{hi}: {m.sum():3d} heights, median delta* {np.median(d[m]):.3f}, misses {np.mean(miss[m]):.0%}")
