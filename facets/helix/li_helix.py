"""A double strand (2026-12-15, Jason Viera Sr.: "build the bridge with a polynomial ... do it in a DNA strand").
Strand A (critical line): Li's coefficients lambda_n = sum_rho [1 - (1 - 1/rho)^n]; RH <=> all lambda_n >= 0. Computed
  from the 1500 zeros plus a tail correction (n + n^2)(log(T/2pi) + 1)/(2 pi T).
Strand B (p-adic): the Bernoulli numbers B_2n, i.e. zeta(1 - 2n) = -B_2n/(2n), with their p-adic sizes v_p and
  Kummer class n mod (p - 1)/2.
Base pairs: n-th Li coefficient against the n-th Bernoulli datum. The bridge exists on paper: Li's arithmetic formula
contains zeta(j) at positive integers, and zeta(2k) = (-1)^(k+1) B_2k (2 pi)^(2k) / (2 (2k)!) -- the Bernoulli numbers ARE
inside lambda_n, but multiplied by pi^(2k), which has no p-adic meaning. Test: does the oscillating part of lambda_n
carry any trace of the p-adic strand?  Usage: python3 li_helix.py"""
import json, numpy as np
from fractions import Fraction
from sympy import bernoulli
Z = np.load('../../data/zeros1500.npy').astype(float); T = Z.max()
rho = 0.5 + 1j*Z
N = 40; n = np.arange(1, N+1)
lam = np.array([2*np.sum(np.real(1 - (1 - 1/rho)**k)) for k in n]) + (n + n**2)*(np.log(T/(2*np.pi)) + 1)/(2*np.pi*T)
smooth = n/2*(np.log(n) + np.euler_gamma - 1 - np.log(2*np.pi)) + 1      # leading asymptotic (Voros), rough
osc = lam - smooth
def vp(q, p):
    q = Fraction(q); num, den, v = q.numerator, q.denominator, 0
    if num == 0: return 0
    while num % p == 0: num //= p; v += 1
    while den % p == 0: den //= p; v -= 1
    return v
out = {'lambda': lam.tolist()}
print(" n | lambda_n (strand A) | oscillating part | v_5(B_2n/2n)  v_7(B_2n/2n) (strand B)")
B = [Fraction(bernoulli(2*k))/(2*k) for k in n]
v5 = np.array([vp(b, 5) for b in B]); v7 = np.array([vp(b, 7) for b in B])
for k in range(0, N, 4):
    print(f"{n[k]:2d} | {lam[k]:10.4f}          | {osc[k]:+8.4f}         | {v5[k]:+d}            {v7[k]:+d}")
print(f"all lambda_n positive for n <= {N}: {bool((lam > 0).all())}  (RH -> all positive)")
for p, v in ((5, v5), (7, v7)):
    c = np.corrcoef(osc, v)[0, 1]
    cls = [np.mean(osc[(n % ((p-1)//2)) == r]) for r in range((p-1)//2)] if p > 3 else []
    print(f"p = {p}: correlation(oscillating Li part, p-adic size of B_2n/2n) = {c:+.2f}; mean oscillation by Kummer class: "
          + ", ".join(f"{x:+.3f}" for x in cls))
    out[f'corr_p{p}'] = float(c)
json.dump(out, open('li_helix.json', 'w'), indent=1)
