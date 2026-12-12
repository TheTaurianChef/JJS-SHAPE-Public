import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0,_HERE); _sys.path.insert(0,_os.path.join(_HERE,'..'))
import math, numpy as np
def primes(M):
    sv=np.ones(M+1,bool); sv[:2]=False
    for p in range(2,int(M**.5)+1):
        if sv[p]: sv[p*p::p]=False
    return np.nonzero(sv)[0]
def two_squares(p):
    x=pow(next(g for g in range(2,p) if pow(g,(p-1)//2,p)==p-1),(p-1)//4,p); a,b=p,x
    while b*b>p: a,b=b,a%b
    return b, math.isqrt(p-b*b)
def logS(k,p,typ,ab):
    # S_k(p) for the CM form of y^2 = x^3 - x: a(p) = 0 at inert p, a(p) = alpha + conj(alpha) at split p
    if typ=='inert': return (k//2)*math.log(p) if k%2==0 else -math.inf
    # split: S_k = (alpha^(k+1) - abar^(k+1)) / (alpha - abar), |alpha| = sqrt p, angle th
    a,b=ab; th=math.atan2(b,a); v=abs(math.sin((k+1)*th)/math.sin(th))
    return (k/2)*math.log(p)+math.log(v) if v>0 else -math.inf
print("D_k = product of the lift coefficients S_k(p) over primes p <= x (even levels; odd levels vanish at inert primes)")
for x in (10**3,10**4,10**5,10**6):
    P=[int(p) for p in primes(x) if p>2]
    inert=[p for p in P if p%4==3]; split=[(p,two_squares(p)) for p in P if p%4==1]
    th_in=sum(math.log(p) for p in inert); th_sp=sum(math.log(p) for p,_ in split)
    rows=[]
    for k in (2,4,8,16):
        forced=(k/2)*th_in                                  # exact divisibility at inert primes
        size=forced+sum(logS(k,p,'split',ab) for p,ab in split)
        rows.append(f"k={k:2d}: forced {forced:9.0f}  size {size:9.0f}  gap {size-forced:9.0f}  gap/x {(size-forced)/x:.3f}  gap/√x {(size-forced)/math.sqrt(x):7.1f}")
    print(f"x = {x:,}: inert primes {len(inert)}, split {len(split)}\n   "+"\n   ".join(rows))
