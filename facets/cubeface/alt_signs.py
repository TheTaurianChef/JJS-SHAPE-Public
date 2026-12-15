"""Alternating-sign combinations on the cube face (2026-12-15, Jason Viera Sr.: "Can we cancel factorial growth by using
an inverse value or negative value?" -> test signed combinations).
kummer_face.py used binomial signs (the m-th mixed differences). Here the signs and sizes of the coefficients are FREE:
lattice reduction (LLL) searches all integer combinations  q = sum_j c_j * B_kj/kj  over the 16 face points
k = 62 + 12 i + 60 l (i, l = 0..3) for ones that are divisible by a target M = 5^e 7^e 11^f 13^f while |q| is small.
Product formula: a nonzero q always has gain <= size + (log of the cleared denominator), so cancellation can at best
push gain/size up to about 1, never past it. The question is what the coefficients cost to get there.
Weight W trades coefficient height against |q|.  Usage: python3 alt_signs.py"""
import json, math
from fractions import Fraction
from sympy import bernoulli
from fpylll import IntegerMatrix, LLL
P = (5, 7, 11, 13)
ks = [62 + 12*i + 60*l for i in range(4) for l in range(4)]
a = [Fraction(bernoulli(k))/k for k in ks]
L = 1
for x in a: L = L*x.denominator//math.gcd(L, x.denominator)
A = [int(x*L) for x in a]
def vp(q, p):
    n, dd, v = abs(q.numerator), q.denominator, 0
    while n % p == 0: n //= p; v += 1
    while dd % p == 0: dd //= p; v -= 1
    return v
def stats(c):
    q = sum(ci*x for ci, x in zip(c, a))
    if q == 0: return None
    v = [vp(q, p) for p in P]
    gain = sum(max(vi, 0)*math.log(p) for vi, p in zip(v, P))
    size = math.log(abs(q.numerator)) - math.log(q.denominator)
    return dict(v=v, gain=gain, size=size, logH=math.log(max(abs(ci) for ci in c)), ratio=gain/size)
# baseline: binomial (3,3) corner of the face
from math import comb
base = [(-1)**(6-i-l)*comb(3, i)*comb(3, l) for i in range(4) for l in range(4)]
out = {'baseline_(3,3)': stats(base)}
print(f"baseline binomial (3,3): {out['baseline_(3,3)']}")
n = len(A); BIG = 10**900
print("target e | weight | coef height log H | divisibility found | log(divisor) | size log|q| | gain/size")
rows = []
for e in (2, 4, 6, 8, 10):
    M = 5**e * 7**e * 11**(e//2) * 13**(e//2)
    for W in (10**0, 10**20, 10**60, 10**120):
        B = IntegerMatrix(n+1, n+2)
        for j in range(n):
            B[j, j] = W                    # penalise coefficient height
            B[j, n] = A[j]                 # the size of the combination (cleared)
            B[j, n+1] = BIG*(A[j] % M)     # enforce divisibility by M
        B[n, n+1] = BIG*M
        LLL.reduction(B)
        best = None
        for r in range(n+1):
            if B[r, n+1] != 0: continue
            c = [B[r, j]//W for j in range(n)]
            if not any(c): continue
            s = stats(c)
            if s and (best is None or s['ratio'] > best['ratio']): best = s
        if best:
            best.update(e=e, logW=round(math.log10(W)))
            rows.append(best)
            print(f"   {e:2d}    | 1e{best['logW']:<4d} | {best['logH']:8.1f}          | {best['v']} | {best['gain']:8.1f}     | {best['size']:8.1f}    | {best['ratio']:.3f}")
out['lll'] = rows
json.dump(out, open('alt_signs.json', 'w'), indent=1)
