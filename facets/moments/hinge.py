"""Hinged windows (Jason Viera Sr.: "they don't have hinges ... a shape that was square, but that when you unfolded it, it
could be unfolded into a rectangle, and that rectangle folded into an L, and that L folded into a full square"; "it
decreases the cost").
Long-run model (see longrun.py): the Alpoge-Furman matrix behaves like S = kernel(x_rho - x_sigma) on the zeros, kernel =
normalised Fourier transform of the window psi on [-1/2, 1/2] (width 1 = the X <= T ceiling: the prime-side second
moment needs supp(phi*phi) inside [-log X, log X], X <= T). Zero statistics: GUE (CUE samples).
  A. Hinged foldings in ONE matrix: feeler blocks for two foldings side by side (weights w, 1-w). Is it better than
     the single window with the combined shape?
  B. Unfolding into a longer rectangle: window width 1.5 and 2 (crosses the ceiling, i.e. needs reach past the height).
  C. Refolding within the allowed width for the finer level: the window shape that maximises the 4-moment bound.
Usage: python3 hinge.py"""
import json, math, numpy as np, scipy.optimize as so
from longrun import cue, best_poly

rng = np.random.default_rng(7); SAMPLES = [cue(1200, rng) for _ in range(3)]; P = 1200.0
def kernel_from(psi, width=1.0):
    s = np.linspace(-width/2, width/2, 3001); p = psi(s); I = np.trapezoid(p, s)
    xs = np.linspace(0, 80, 40001); k = np.trapezoid(p[None, :]*np.cos(2*np.pi*xs[:, None]*s[None, :]), s, axis=1)/I
    return lambda x: np.interp(np.abs(x), xs, k, right=0.0)
def stats(kern):
    ms = []; mx = 0
    for x in SAMPLES:
        D = x[:, None] - x[None, :]; D = (D + P/2) % P - P/2
        lam = np.linalg.eigvalsh(kern(D)); ms.append([np.sum(lam**k)/len(x) for k in range(1, 5)]); mx = max(mx, lam.max())
    m = np.mean(ms, 0); b2 = 2*m[0] - m[1]; b4, _ = best_poly(list(m), 4, max(3.0, 1.05*mx))
    return dict(R=float(m[1]), m3=float(m[2]), m4=float(m[3]), bound2=float(b2), bound4=float(b4))
ind = lambda s: np.where(np.abs(s) <= 0.5, 1.0, 0.0)
mt = lambda s: np.where(np.abs(s) <= 0.5, np.cos(math.sqrt(2)*s), 0.0)
out = {}
if __name__ == "__main__":
    print("A. hinged foldings side by side in one matrix vs one window of the combined shape", flush=True)
    k1, k2 = kernel_from(ind), kernel_from(lambda s: np.where(np.abs(s) <= 0.5, np.cos(np.pi*s)**2, 0.0))
    for w in (0.5,):
        hinged = lambda x, w=w: w*k1(x) + (1 - w)*k2(x)            # Gram of concatenated, weighted feeler blocks
        I1 = 1.0; I2 = 0.5                                         # integrals of the two shapes (indicator, cos^2)
        comb = kernel_from(lambda s, w=w: w*ind(s)/I1 + (1 - w)*np.where(np.abs(s) <= 0.5, np.cos(np.pi*s)**2, 0.0)/I2)
        a, b = stats(hinged), stats(comb); out['A'] = dict(hinged=a, combined=b)
        print(f"  hinged (square + rounded, half each): R {a['R']:.4f}, 2-moment {a['bound2']:.4f}, 4-moment {a['bound4']:.4f}")
        print(f"  one window, combined shape:           R {b['R']:.4f}, 2-moment {b['bound2']:.4f}, 4-moment {b['bound4']:.4f}", flush=True)
    print("B. unfolding into a longer rectangle (width > 1 crosses the reach ceiling)", flush=True)
    out['B'] = {}
    for wd in (1.0, 1.5, 2.0):
        r = stats(kernel_from(lambda s, wd=wd: np.where(np.abs(s) <= wd/2, 1.0, 0.0), wd)); out['B'][wd] = r
        print(f"  width {wd}: R {r['R']:.4f}, 2-moment {r['bound2']:.4f}, 4-moment {r['bound4']:.4f}", flush=True)
    print("C. refolding within width 1 for the 4-moment level (window = positive even cosine series, optimised)", flush=True)
    def shape(c):
        return lambda s: np.where(np.abs(s) <= 0.5, np.maximum(1 + sum(ci*np.cos(2*np.pi*(i + 1)*s) for i, ci in enumerate(c)), 0.0), 0.0)
    best = {'val': -1}
    def neg(c):
        r = stats(kernel_from(shape(c)))
        if r['bound4'] > best['val']: best.update(val=r['bound4'], c=list(map(float, c)), r=r)
        return -r['bound4']
    for name, psi in (('indicator', ind), ('Montgomery-Taylor', mt)):
        r = stats(kernel_from(psi)); out['C_' + name] = r
        print(f"  {name}: R {r['R']:.4f}, 2-moment {r['bound2']:.4f}, 4-moment {r['bound4']:.4f}", flush=True)
    so.minimize(neg, np.zeros(3), method='Nelder-Mead', options={'maxfev': 60, 'xatol': 1e-3, 'fatol': 1e-4})
    out['C_best'] = best
    print(f"  best refolded window (cosine coefficients {np.round(best['c'], 3).tolist()}): R {best['r']['R']:.4f}, "
          f"2-moment {best['r']['bound2']:.4f}, 4-moment {best['r']['bound4']:.4f}", flush=True)
    json.dump(out, open('hinge.json', 'w'), indent=1, default=str)
