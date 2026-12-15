"""A factorial reducer brought in from outside (2026-12-15, Jason Viera Sr.: "What if we use an external function that was
a factorial reducer ... and introduced it from the outside?").  Beukers/Apery template: an INTEGRAL shows a quantity is
tiny (analysis, outside), arithmetic shows it is a whole number times known denominators (inside).
Bernoulli numbers have such an integral:  B_k/k = (-1)^(k/2+1) 2 int_0^inf t^(k-1)/(e^(2 pi t) - 1) dt
                                                = (-1)^(k/2+1) 2 (k-1)! zeta(k) / (2 pi)^k.
Since 1/(e^x - 1) = sum_m e^(-m x), a Laguerre-type (Rodrigues / orthogonality) choice of weights kills the terms m = 1..n-1
exactly: the outside reducer cancels the factorial completely and leaves only m >= n, i.e. about n^(-k).
Question: are those weights rational, so the arithmetic (Kummer divisibility) survives?
Line through the face: k_i = 62 + 12 i, i = 0..n-1.  Usage: python3 outside_reducer.py"""
import json
import mpmath as mp
from fractions import Fraction
from sympy import bernoulli
mp.mp.dps = 400
out = {}
for n in (2, 4, 6, 8):
    ks = [62 + 12*i for i in range(n)]
    # weights x_i on zeta(k_i): kill sum_m m^(-k_i) for m = 1..n-1  (Vandermonde in y_m = m^(-12))
    A = mp.matrix(n, n); rhs = mp.matrix(n, 1)
    for r in range(n-1):
        m = r + 1
        for i, k in enumerate(ks): A[r, i] = mp.mpf(m)**(-k)
    for i in range(n): A[n-1, i] = 1 if i == 0 else 0   # normalise x_0 = 1
    rhs[n-1] = 1
    x = mp.lu_solve(A, rhs)
    val = sum(x[i]*mp.zeta(k) for i, k in enumerate(ks))
    plain = mp.zeta(ks[0])
    # the same combination written on the Bernoulli numbers: c_i = x_i (2pi)^k_i / (2 (k_i-1)!)  (sign is + for these k)
    c = [x[i]*(2*mp.pi)**k/(2*mp.factorial(k-1)) for i, k in enumerate(ks)]
    ratios = [c[i+1]/c[i] for i in range(n-1)] if n > 1 else []
    # is c_{i+1}/c_i rational?  it equals (x_{i+1}/x_i) * (2 pi)^12 * (k_i-1)!/(k_{i+1}-1)!, with x rational
    # check: the step factor carried by every ratio is (2 pi)^12
    step = (2*mp.pi)**12
    out[n] = dict(log10_value=float(mp.log10(abs(val))), log10_plain_zeta=float(mp.log10(plain)),
                  reduction_digits=float(mp.log10(plain/abs(val))), step_factor=float(step))
    print(f"n = {n}: outside-reduced combination of zeta(k) = 10^{float(mp.log10(abs(val))):.1f} "
          f"(factorial cancelled; {float(mp.log10(plain/abs(val))):.0f} digits smaller than one term)")
# the coefficient ratio each step carries: archimedean (2 pi)^12 vs Dwork (2 pi_D)^12 = 2^12 (-p)^(12/(p-1)), rational
print(f"\nEach step of 12 in k multiplies the Bernoulli weights by (2 pi)^12 = {float(step):.4e}: transcendental (pi),")
print("so the reduced combination is NOT a rational combination of Bernoulli numbers; no divisibility is defined.")
dw = {}
for p in (2, 3, 5, 7, 13):
    v = Fraction(2**12) * Fraction(-p)**(12//(p-1))
    dw[p] = str(v)
    print(f"  Dwork side p = {p:2d}: (2 pi_D)^12 = 2^12 (-p)^(12/(p-1)) = {v}  (rational), mismatch vs (2 pi)^12: "
          f"10^{float(mp.log10(step/abs(v))):.1f}")
out['dwork_step'] = dw
# sanity: the integral formula
k = 62
lhs = mp.mpf(Fraction(bernoulli(k)).numerator)/Fraction(bernoulli(k)).denominator/k
rhs_ = (-1)**(k//2+1)*2*mp.factorial(k-1)*mp.zeta(k)/(2*mp.pi)**k
print(f"\ncheck B_62/62 vs integral formula: relative error {float(abs(lhs-rhs_)/abs(lhs)):.1e}")
json.dump(out, open('outside_reducer.json', 'w'), indent=1)
