"""The Teichmuller tower wired into counting (2026-12-15, Jason Viera Sr.: "use that as our multiplicity, put it in a
function, and call it every time we go to count").
The Teichmuller function packaged over all clocks mod p^m is the p-adic world of Kubota-Leopoldt. Its free multiplicity is
the Kummer congruences: with the Euler factor at p removed, zeta*(1-k) = (1 - p^(k-1)) zeta(1-k) = -(1 - p^(k-1)) B_k / k
agrees mod p^m whenever k = k' mod (p-1) p^(m-1). Test: how much p-divisibility the differences get, for free.
Usage: python3 kummer_tower.py"""
import json
from fractions import Fraction
from sympy import bernoulli
def zstar(k, p): return -(1 - Fraction(p)**(k-1))*Fraction(bernoulli(k))/k
def vp(q, p):
    if q == 0: return 99
    n, d, v = q.numerator, q.denominator, 0
    while n % p == 0: n //= p; v += 1
    while d % p == 0: d //= p; v -= 1
    return v
out = []
for p, k in ((5, 2), (5, 6), (7, 4), (11, 2)):
    print(f"p = {p}, start k = {k}: divisibility of zeta*(1-k') - zeta*(1-k) for k' = k + (p-1) p^(m-1)")
    for m in (1, 2, 3):
        k2 = k + (p-1)*p**(m-1)
        v = vp(zstar(k2, p) - zstar(k, p), p)
        out.append(dict(p=p, k=k, m=m, k2=k2, v=v))
        print(f"   m = {m}: k' = {k2:4d} -> divisible by {p}^{v} (guaranteed at least {p}^{m})")
json.dump(out, open('kummer_tower.json', 'w'), indent=1)
