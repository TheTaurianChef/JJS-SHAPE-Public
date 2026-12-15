"""Two-variable integrality engine with vanishing forced along Frobenius-like curves (2026-12-15, Jason Viera Sr.:
"a mechanism that brings a return value of multiplicity which could be the matrix squared" -> Weil's square C x C, where
multiplicity comes from the graph of Frobenius; here: rerun the 2D engine with factors vanishing along y = x^p).
Q = product of integer polynomials f_i^(w_i) on [0,1]^2; c = -log sup|Q| / (deg_x + deg_y) gives psi(x) >= c x.
Exact LP over exponents (HiGHS) on a 401 x 401 grid. Baseline 2D (no curve factors): c = 0.8412; 1D ceiling ~0.864.
Usage: python3 frobenius_curve.py"""
import json, numpy as np
from scipy.optimize import linprog
g = np.linspace(1e-4, 1-1e-4, 401); X, Y = np.meshgrid(g, g)
base = [(X*(1-X), 2, 0, 'x(1-x)'), (Y*(1-Y), 0, 2, 'y(1-y)'), (2*X-1, 1, 0, '2x-1'), (2*Y-1, 0, 1, '2y-1'),
        (5*X**2-5*X+1, 2, 0, '5x^2-5x+1'), (5*Y**2-5*Y+1, 0, 2, '5y^2-5y+1'), (X-Y, 1, 1, 'x-y')]
curves = {'y - x^2': (Y-X**2, 2, 1), 'y - x^3': (Y-X**3, 3, 1), 'y - x^5': (Y-X**5, 5, 1),
          'x - y^2': (X-Y**2, 1, 2), 'y - x^2 twisted (y-x)(y-x^2)': ((Y-X)*(Y-X**2), 2, 2),
          '(x^2 - y)(y^2 - x)': ((X**2-Y)*(Y**2-X), 2, 2)}
def lp(F):
    L = np.array([np.log(np.abs(f)+1e-300).ravel() for f, *_ in F]); D = np.array([dx+dy for _, dx, dy, *_ in F], float)
    n = len(F)                                   # variables: w_1..w_n, s ; minimise s  s.t. L^T w - s <= 0, D.w = 1
    res = linprog(np.r_[np.zeros(n), 1], A_ub=np.c_[L.T, -np.ones(L.shape[1])], b_ub=np.zeros(L.shape[1]),
                  A_eq=[np.r_[D, 0]], b_eq=[1], bounds=[(0, None)]*n + [(None, None)], method='highs')
    w = res.x[:n]
    return -res.x[n], {F[i][-1]: round(float(w[i]/w.max()), 3) for i in range(n) if w[i] > 1e-6*w.max()}
out = {}
c, w = lp(base); out['baseline'] = dict(c=c, weights=w)
print(f"baseline 2D factors: c = {c:.4f}  uses {w}")
allc = list(base)
for name, (f, dx, dy) in curves.items():
    c, w = lp(base + [(f, dx, dy, name)]); out[name] = dict(c=c, weights=w)
    print(f"+ {name:45s}: c = {c:.4f}  uses {w}")
    allc.append((f, dx, dy, name))
c, w = lp(allc); out['all curves'] = dict(c=c, weights=w)
print(f"all curve factors together                   : c = {c:.4f}  uses {w}")
json.dump(out, open('frobenius_curve.json', 'w'), indent=1)
# forcing: require the curve factor y - x^2 to carry a share f of the total degree (vanishing order along the curve)
print("forced vanishing along y = x^2 (share of the degree spent on the curve factor):")
F = base + [(Y-X**2, 2, 1, 'y - x^2')]
L = np.array([np.log(np.abs(f)+1e-300).ravel() for f, *_ in F]); D = np.array([dx+dy for _, dx, dy, *_ in F], float); n = len(F)
forced = {}
for share in (0, 0.1, 0.25, 0.5, 0.75):
    A_ub = np.c_[L.T, -np.ones(L.shape[1])]; b_ub = np.zeros(L.shape[1])
    row = np.zeros(n+1); row[n-1] = -D[n-1]; A_ub = np.vstack([A_ub, row]); b_ub = np.r_[b_ub, -share]
    r = linprog(np.r_[np.zeros(n), 1], A_ub=A_ub, b_ub=b_ub, A_eq=[np.r_[D, 0]], b_eq=[1],
                bounds=[(0, None)]*n + [(None, None)], method='highs')
    forced[share] = -r.x[n]; print(f"   share {share:.2f}: c = {-r.x[n]:.4f}")
out['forced_y_minus_x2'] = forced
json.dump(out, open('frobenius_curve.json', 'w'), indent=1)
