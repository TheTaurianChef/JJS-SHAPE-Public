"""Two-variable 'tiny whole number means zero' engine (2026-12-15, Jason Viera Sr.: the wave over a surface).
For Q in Z[x, y] with degree d_x in x and d_y in y: lcm(1..k d_x+1) lcm(1..k d_y+1) int int Q^k is a positive integer,
so psi-growth gives c = -log(sup_[0,1]^2 |Q|) / (d_x + d_y) in psi(x) >= c x.  Separable products reproduce the
one-variable value; the question is whether genuinely two-variable factors push c past the one-variable ceiling 0.864.
Usage: python3 tiny_means_zero_2d.py"""
import json, numpy as np, scipy.optimize as so
g = np.linspace(1e-4, 1-1e-4, 801); X, Y = np.meshgrid(g, g)
F = [  # (values, degree in x, degree in y, name)
 (X*(1-X), 2, 0, 'x(1-x)'), (Y*(1-Y), 0, 2, 'y(1-y)'), (2*X-1, 1, 0, '2x-1'), (2*Y-1, 0, 1, '2y-1'),
 (5*X**2-5*X+1, 2, 0, '5x^2-5x+1'), (5*Y**2-5*Y+1, 0, 2, '5y^2-5y+1'),
 (X-Y, 1, 1, 'x-y'), (1-X*Y, 1, 1, '1-xy'), (X+Y-1, 1, 1, 'x+y-1'), (X+Y-2*X*Y, 1, 1, 'x+y-2xy'),
 (1-X-Y+2*X*Y, 1, 1, '1-x-y+2xy'), ((X-Y)**2-X*Y*(1-X)*(1-Y), 2, 2, '(x-y)^2-xy(1-x)(1-y)')]
L = np.array([np.log(np.abs(f)+1e-300).ravel() for f, *_ in F]); D = np.array([dx+dy for _, dx, dy, _ in F], float)
def c_of(w):
    w = np.abs(w)
    return -np.max(w @ L)/np.sum(w*D)
def best(idx, seeds=8):
    res = []
    for s in range(seeds):
        w0 = np.random.default_rng(s).random(len(idx))
        r = so.minimize(lambda w: -c_of(np.bincount(idx, np.abs(w), len(F)) if False else _full(idx, w)), w0,
                        method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-7, 'fatol': 1e-10})
        res.append(-r.fun)
    return max(res)
def _full(idx, w):
    v = np.zeros(len(F)); v[list(idx)] = np.abs(w); return v
out = {}
sets = {'separable (x(1-x), y(1-y), 2x-1, 2y-1, 5x^2-5x+1, 5y^2-5y+1)': [0, 1, 2, 3, 4, 5],
        'plus x-y': [0, 1, 2, 3, 4, 5, 6], 'plus 1-xy': [0, 1, 2, 3, 4, 5, 7],
        'plus x+y-1, x+y-2xy, 1-x-y+2xy': [0, 1, 2, 3, 4, 5, 8, 9, 10],
        'all two-variable factors': list(range(len(F)))}
print("c in psi(x) >= c x (one-variable ceiling about 0.864; c = 1 is the prime number theorem)")
for name, idx in sets.items():
    c = best(np.array(idx)); out[name] = c
    print(f"   {name:62s}: c = {c:.4f}", flush=True)
json.dump(out, open('tiny_means_zero_2d.json', 'w'), indent=1)
