"""Swap in Dwork's pi (2026-12-15, Jason Viera Sr.: "So use pi" -- "Yes, let's try it").
Dwork's p-adic pi satisfies pi_D^(p-1) = -p, so v_p(pi_D) = 1/(p-1). Replace the real (2 pi)^(2k) in
zeta(2k) = (-1)^(k+1) B_2k (2 pi)^(2k) / (2 (2k)!) by (2 pi_D)^(2k): zeta_D(2k). By Legendre, v_p((2k)!) = (2k - s_p(2k))/(p-1)
(s_p = digit sum in base p), so v_p(pi_D^(2k)/(2k)!) = s_p(2k)/(p-1): Dwork's pi cancels the factorial's p-adic size
EXACTLY, leaving only a digit sum. Test: does the p-adic strand (Bernoulli divisibility, Kummer, irregular primes) now come
through in zeta_D(2k)?  Usage: python3 dwork_swap.py"""
import json
from fractions import Fraction
from sympy import bernoulli
def vp_int(n, p):
    v = 0
    while n % p == 0 and n: n //= p; v += 1
    return v
def vp(q, p):
    q = Fraction(q); return vp_int(abs(q.numerator), p) - vp_int(q.denominator, p)
def sp(n, p):
    s = 0
    while n: s += n % p; n //= p
    return s
out = []
for p in (5, 7, 37):
    print(f"p = {p}: p-adic size of zeta(2k) with Dwork's pi:  v_p(B_2k) + v_p(2^2k/2) + s_p(2k)/(p-1)")
    for k in ((1, 2, 3, 4, 5, 6, 10, 16) if p != 37 else (2, 16, 17, 18, 34, 52)):
        B = Fraction(bernoulli(2*k)); v = vp(B, p) + sp(2*k, p)/(p-1) + (vp_int(2, p)*(2*k) - vp_int(2, p))
        vreal_fact = -vp_int(1, 1) if False else -(2*k - sp(2*k, p))//(p-1)
        out.append(dict(p=p, k=k, vB=vp(B, p), digit=sp(2*k, p), v_dwork=v, v_without=vp(B, p) - (2*k - sp(2*k, p))/(p-1)))
        print(f"   2k = {2*k:3d}: v_p(B_2k) = {vp(B, p):+d}, digit part {sp(2*k, p)}/{p-1} -> zeta_D(2k) has p-adic size "
              f"{v:+.3f}   (with no pi at all: {vp(B, p) - (2*k - sp(2*k, p))/(p-1):+.3f}, falling like -2k/(p-1))")
json.dump(out, open('dwork_swap.json', 'w'), indent=1)
