# Where does the mirrored swap polynomial lose the line? Separate degree k and base b (Jason Viera Sr. & Claude, 23 Dec 2026)
import numpy as np, mpmath as mp
from math import comb
mp.mp.dps=40
def coeffs(k,z):  # R(s) = sum_n z^n (n+s)^k = sum_j C(k,j) s^(k-j) Li_{-j}(z)   (coefficients, highest power first)
    c=[mp.mpf(0)]*(k+1)
    for j in range(k+1):
        L=1/(1-z) if j==0 else mp.polylog(-j,z)
        c[j]+=comb(k,j)*L            # coefficient of s^(k-j)
    return c
def mirrored(k,z,sign):
    import sympy as sp
    s=sp.symbols('s'); c=coeffs(k,z)
    R=sum(sp.Float(str(c[j]),40)*s**(k-j) for j in range(k+1))
    M=sp.Poly(sp.expand(R+sign*R.subs(s,1-s)),s)
    r=[complex(x) for x in M.nroots(n=30,maxsteps=200)]
    return sum(abs(x.real-0.5)>1e-8 for x in r), len(r)
bases=[2,2.5,3,4,5,6,7,8,9,10,11,12,13,15,17,20,25,30,40,60,100]
print('off-line zeros of R(s)+R(1-s)  [rows: degree k; columns: base b]')
print('  k  '+' '.join(f'{b:>4}' for b in bases))
for k in range(1,16):
    row=[mirrored(k,mp.mpf(1)/b,+1)[0] for b in bases]
    print(f' {k:2d}  '+' '.join(f'{x:>4}' for x in row))
print('\nsame for R(s)-R(1-s)')
print('  k  '+' '.join(f'{b:>4}' for b in bases))
for k in range(1,16):
    row=[mirrored(k,mp.mpf(1)/b,-1)[0] for b in bases]
    print(f' {k:2d}  '+' '.join(f'{x:>4}' for x in row))
