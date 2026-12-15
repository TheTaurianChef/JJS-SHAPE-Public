"""Factorial reducer on [0, 1] with Legendre polynomials (2026-12-15, Jason Viera Sr.: "So we have to try something else" ->
rebuild the outside reducer on the interval [0, 1], Beukers-style, where no pi enters).
Bernoulli POLYNOMIALS B_k(x) have rational coefficients, and Kummer's congruences hold for B_k(x)/k at p-integral x.
Face line (Kummer difference, step 12, from k0 = 62):  D_m(x) = sum_j (-1)^(m-j) C(m, j) B_(k0+12j)(x) / (k0+12j).
Reducer: the shifted Legendre polynomial P_n (integer coefficients, Rodrigues: (1/n!) d^n [x^n (1-x)^n]).
I(m, n) = int_0^1 P_n(x) D_m(x) dx is RATIONAL (no pi). Analytically B_k(x) ~ k!/(2 pi)^k cos(2 pi x), and P_n is
orthogonal to all polynomials of degree < n, so the integral is reduced by about pi^n / (2n+1)!! (spherical Bessel j_n(pi)).
Measured: size log|I|, its denominator, the divisibility of the numerator by 5, 7, 11, 13 (Kummer guarantees 5^m 7^m on the
values), and the engine ratio gain/size for the cleared integer.  Usage: python3 legendre_reducer.py"""
import json, math
from sympy import bernoulli, symbols, Poly, Rational, binomial, diff, integrate, factorial, expand
x = symbols('x'); P = (5, 7, 11, 13); k0, step = 62, 12
def vp(n, p):
    v = 0
    while n % p == 0 and n: n //= p; v += 1
    return v
bp = {}
def Bk(k):
    if k not in bp: bp[k] = Poly(bernoulli(k, x), x)
    return bp[k]
def Dm(m):
    s = Poly(0, x, domain='QQ')
    for j in range(m+1):
        k = k0 + step*j
        s += Bk(k) * Rational((-1)**(m-j)*binomial(m, j), k)
    return s
def legendre(n):
    return Poly(expand(diff(x**n*(1-x)**n, x, n)/factorial(n)), x)
def integral01(poly):
    # exact int_0^1 of a polynomial
    return sum(Rational(c, 1)/(e[0]+1) for e, c in zip(poly.monoms(), poly.coeffs()))
rows = []
print(" m |  n | log10|I|  | log10 denom | v5 v7 v11 v13 of numerator | gain/size (cleared) | log10|D_m(0)| for scale")
for m in (0, 1, 2, 3):
    D = Dm(m); scale = abs(float(D.eval(0))) if D.eval(0) != 0 else float('nan')
    for n in (1, 2, 4, 8, 16, 24, 32):
        I = integral01(legendre(n)*D)
        if I == 0:
            print(f" {m} | {n:2d} | exactly 0"); continue
        num, den = abs(I.p), I.q
        v = [vp(num, p) for p in P]
        gain = sum(vi*math.log(p) for vi, p in zip(v, P))
        size = math.log(num)
        r = dict(m=m, n=n, log10_I=math.log10(num)-math.log10(den), log10_den=math.log10(den), v=v, ratio=gain/size,
                 log10_scale=math.log10(scale) if scale == scale else None)
        rows.append(r)
        print(f" {m} | {n:2d} | {r['log10_I']:8.1f}  | {r['log10_den']:8.1f}    | {v}                | {r['ratio']:.3f}"
              f"              | {r['log10_scale']:.1f}")
json.dump(rows, open('legendre_reducer.json', 'w'), indent=1)
