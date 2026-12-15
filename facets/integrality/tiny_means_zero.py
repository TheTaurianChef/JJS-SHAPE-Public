"""'Tiny whole number means zero' as an engine (2026-12-15, Jason Viera Sr.: "Run the test").
The classical one-variable engine (Chebyshev, Gelfond-Schnirelman, Nair): for P in Z[x] of degree n,
lcm(1..n+1) * int_0^1 P(x)^2k dx is a positive integer, so it is >= 1. That forces
    psi(x) >= c x,  c = -log t,  t = (sup_[0,1] |P|)^(1/deg P),
because lcm(1..N) = e^psi(N). The best possible t is the 'integer Chebyshev constant' of [0,1].
Test: build P from products of integer polynomials, optimise their exponents, and see how close c gets to 1
(c = 1 would be the prime number theorem; RH-strength needs far more).  Usage: python3 tiny_means_zero.py"""
import json, numpy as np, scipy.optimize as so
x = np.linspace(1e-6, 1-1e-6, 200001)
F = [(x*(1-x), 2, 'x(1-x)'), (2*x-1, 1, '2x-1'), (5*x**2-5*x+1, 2, '5x^2-5x+1'), (6*x**2-6*x+1, 2, '6x^2-6x+1'),
     (13*x**2-13*x+3, 2, '13x^2-13x+3'), (29*x**4-58*x**3+40*x**2-11*x+1, 4, '29x^4-58x^3+40x^2-11x+1')]
L = np.array([np.log(np.abs(f)+1e-300) for f, _, _ in F]); D = np.array([d for _, d, _ in F], float)
def c_of(w):
    w = np.abs(w); w = w/np.sum(w*D)                # normalise to total degree 1
    return -np.max(w @ L)                           # -log t
out = []
print("c in psi(x) >= c x, from the 'tiny whole number must be zero' engine (c = 1 is the prime number theorem)")
for k in range(1, len(F)+1):
    best = max((so.minimize(lambda w: -c_of(np.r_[w, np.zeros(len(F)-k)]), np.random.default_rng(s).random(k),
                            method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-6, 'fatol': 1e-9})
                for s in range(6)), key=lambda r: -r.fun)
    c = -best.fun
    out.append(dict(factors=[f[2] for f in F[:k]], c=c))
    print(f"   using {k} factor(s) up to {F[k-1][2]:24s}: c = {c:.4f}", flush=True)
print("   known theory: the best possible c is -log(integer Chebyshev constant of [0,1]) <= -log(0.4213) = 0.864 < 1")
json.dump(out, open('tiny_means_zero.json', 'w'), indent=1)
