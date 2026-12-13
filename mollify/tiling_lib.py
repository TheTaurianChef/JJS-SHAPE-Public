"""Tiling the heights with a fixed library of facet layouts (non-circular for a proof: chosen in advance).
Step 1 (this file, 'train'): tune bump positions at 8 training heights (as in tuned.py) and save the layouts.
Step 2 ('test'): at 24 new heights, each height uses the library tile that hears the nearest zero moved 0.1 off the line
and keeps the most slack; compared with even spacing and the tuned ceiling (about 6.7%).
Usage: python3 tiling_lib.py train | test"""
import sys, math, json, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
from diet import Facet
def stats(x, T):
    f = Facet(np.sort(x)); M = f.form(T); w, V = la.eigh(M, f.K); v = V[:, 0]; qK = (np.conj(v) @ f.K @ v).real
    pres = w[0] - (np.conj(v) @ f.P(T) @ v).real/qK; heard = la.eigvalsh(f.form(T, 0.1), f.K)[0] < 0
    return w[0]/pres, heard
if sys.argv[1] == 'train':
    rng = np.random.default_rng(21); Ts = rng.uniform(1100, 1400, 8); lib = []
    for T in Ts:
        def obj(u):
            x = np.concatenate([[0], np.cumsum(0.3 + np.abs(u))])
            if x[-1] > 9.0: return 10.0
            s, h = stats(x, T); return -s if h else 1.0 + abs(s)
        r = min((minimize(obj, np.full(7, 0.5) + rng.normal(0, 0.15, 7), method='Nelder-Mead', options={'maxiter': 260}) for _ in range(2)), key=lambda r: r.fun)
        x = np.concatenate([[0], np.cumsum(0.3 + np.abs(r.x))]); lib.append(x.tolist()); print(f"  trained at {T:.2f}: slack {-r.fun*100:.2f}%  gaps {np.round(np.diff(x),2).tolist()}", flush=True)
    json.dump(lib, open('tiles.json', 'w'))
else:
    lib = [np.array(x) for x in json.load(open('tiles.json'))]; rng = np.random.default_rng(99); Ts = rng.uniform(1100, 1400, 24)
    even = 0.8*np.arange(8); rows = []
    for T in Ts:
        se, he = stats(even, T); res = [stats(x, T) for x in lib]
        hs = [s for s, h in res if h]; best = max(hs) if hs else np.nan
        rows.append((se if he else np.nan, best, len(hs))); print(f"  T {T:8.2f}: even {se*100:6.3f}% ({'hears' if he else 'deaf'})   best tile {best*100:6.3f}%  ({len(hs)} of {len(lib)} tiles hear)", flush=True)
    R = np.array(rows, float)
    print(f"even spacing: hears at {np.mean(~np.isnan(R[:,0]))*100:.0f}% of heights, median slack {np.nanmedian(R[:,0])*100:.3f}%")
    print(f"library of {len(lib)} tiles: some tile hears at {np.mean(~np.isnan(R[:,1]))*100:.0f}% of heights, median slack {np.nanmedian(R[:,1])*100:.3f}%, worst {np.nanmin(R[:,1])*100:.3f}%")
    print(f"ceiling (tuned at each height, earlier run): median 6.714%")
