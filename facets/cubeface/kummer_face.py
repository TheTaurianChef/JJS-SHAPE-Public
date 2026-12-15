"""Kummer combinations as the auxiliary object, computed over the face of a cube (2026-12-15, Jason Viera Sr.: "add a
feature that creates the face of a cube and then we calculate over the face of the cube, in order to move through those
values").
Kummer's higher congruences: m-th finite differences of B_k/k in steps of d are divisible by p^m whenever (p-1) | d and
(p-1) does not divide k. Two step directions make a FACE: d1 = 12 (covers p = 5, 7) and d2 = 60 (covers p = 5, 7, 11, 13).
The mixed difference D(m1, m2) = Delta_d1^m1 Delta_d2^m2 (B_k/k) at k = 62 (>= m+1, so the Euler factors 1 - p^(k-1) are 1 mod p^m; at k = 2 they are not) is divisible by 5^(m1+m2) 7^(m1+m2) 11^m2 13^m2.
Engine ('tiny whole number must be zero'): this helps only if the divisibility gained can beat the SIZE of D.
For each point of the face: log of the divisibility actually found vs log |D|.  Usage: python3 kummer_face.py"""
import json, math
from fractions import Fraction
from sympy import bernoulli
P = (5, 7, 11, 13); d1, d2 = 12, 60
cache = {}
def b(k):
    if k not in cache: cache[k] = Fraction(bernoulli(k))/k
    return cache[k]
def vp(q, p):
    if q == 0: return 10**9
    n, dd, v = abs(q.numerator), q.denominator, 0
    while n % p == 0: n //= p; v += 1
    while dd % p == 0: dd //= p; v -= 1
    return v
def D(m1, m2, k0=62):
    s = Fraction(0)
    for j1 in range(m1+1):
        for j2 in range(m2+1):
            s += (-1)**(m1-j1+m2-j2)*math.comb(m1, j1)*math.comb(m2, j2)*b(k0 + d1*j1 + d2*j2)
    return s
out = []
print("face point (m1, m2) | divisibility found (5,7,11,13)      | log(divisor) | log|D| (size) | gain/size")
for m1 in range(0, 4):
    for m2 in range(0, 4):
        q = D(m1, m2); v = [vp(q, p) for p in P]
        gain = sum(max(vi, 0)*math.log(p) for vi, p in zip(v, P))
        size = math.log(abs(q.numerator)) - math.log(q.denominator) if q != 0 else float('-inf')
        out.append(dict(m1=m1, m2=m2, v=v, gain=gain, size=size))
        print(f"   ({m1}, {m2})            | v = {v}  (guaranteed {[m1+m2, m1+m2, m2, m2]}) | {gain:8.2f}     | {size:9.2f}     | {gain/max(size, 1e-9):.4f}")
json.dump(out, open('kummer_face.json', 'w'), indent=1)
