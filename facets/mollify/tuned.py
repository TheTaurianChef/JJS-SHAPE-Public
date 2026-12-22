"""Oracle-tuned facet (circular, for a ceiling only): at each height move the 8 bump positions to maximise the slack
(room / pressure along the weakest direction) while the facet still hears the nearest zero moved 0.1 off the line.
Bump heights need no tuning: the weakest direction already chooses the best combination. Compared with even spacing 0.8;
the delta^2 law (C ~ 3.5-10) predicts slack about C x 0.01 at hearing distance 0.1.
Usage: python3 tuned.py"""
import math, numpy as np, scipy.linalg as la
from scipy.optimize import minimize
from diet import Facet
from constant import dstar
rng = np.random.default_rng(11); Ts = rng.uniform(1100, 1400, 10)
def stats(x, T):
    f = Facet(np.sort(x)); M = f.form(T); w, V = la.eigh(M, f.K); v = V[:, 0]; qK = (np.conj(v) @ f.K @ v).real
    pres = w[0] - (np.conj(v) @ f.P(T) @ v).real/qK; heard = la.eigvalsh(f.form(T, 0.1), f.K)[0] < 0
    return w[0]/pres, heard, f, v
x0 = 0.8*np.arange(8); rows = []
for T in Ts:
    s0, h0, f0, v0 = stats(x0, T); d0 = dstar(f0, v0, T)
    def obj(u):
        x = np.concatenate([[0], np.cumsum(0.3 + np.abs(u))])            # gaps >= 0.3, first bump fixed at 0
        if x[-1] > 9.0: return 10.0
        s, h, _, _ = stats(x, T); return -s if h else 1.0 + abs(s)
    best = min((minimize(obj, np.full(7, 0.5) + rng.normal(0, 0.15, 7), method='Nelder-Mead', options={'maxiter': 260, 'xatol': 1e-3, 'fatol': 1e-7}) for _ in range(2)), key=lambda r: r.fun)
    x = np.concatenate([[0], np.cumsum(0.3 + np.abs(best.x))]); s1, h1, f1, v1 = stats(x, T); d1 = dstar(f1, v1, T)
    rows.append((T, s0, d0 or np.nan, s1 if h1 else np.nan, d1 or np.nan, np.round(np.diff(x), 2)))
    print(f"  T {T:8.2f}: even spacing slack {s0*100:6.3f}% (hears from {d0 if d0 else float('nan'):.3f})  ->  tuned slack {s1*100:6.3f}% (hears from {d1 if d1 else float('nan'):.3f}); gaps {np.round(np.diff(x),2).tolist()}", flush=True)
R = np.array([r[:5] for r in rows], float)
print(f"median slack: even {np.nanmedian(R[:,1])*100:.3f}%  tuned {np.nanmedian(R[:,3])*100:.3f}%  (gain x{np.nanmedian(R[:,3]/R[:,1]):.1f}); delta^2 law at 0.1: about {3.5:.1f}-{10:.0f}%")
print(f"C = slack/delta*^2 for the tuned facets: median {np.nanmedian(R[:,3]/R[:,4]**2):.1f}")
