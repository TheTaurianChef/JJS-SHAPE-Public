import math, numpy as np
from fractions import Fraction
def primes(n): return [p for p in range(2,n+1) if all(p%q for q in range(2,int(p**.5)+1))]
def phi(m):
    r=m
    for p in primes(int(m**.5)+1)+[m]:
        pass
    r=m; n=m; q=2
    while q*q<=n:
        if n%q==0:
            while n%q==0: n//=q
            r-=r//q
        q+=1
    if n>1: r-=r//n
    return r
def factor(m):
    f={}; q=2
    while q*q<=m:
        while m%q==0: f[q]=f.get(q,0)+1; m//=q
        q+=1
    if m>1: f[m]=f.get(m,0)+1
    return f
# 1) check Smith's theorem numerically on the 2310 shape: det[gcd(d,d')] = prod phi(d)
N=2310; D=[d for d in range(1,N+1) if N%d==0]
Gm=np.array([[math.gcd(a,b) for b in D] for a in D],float)
sign,logdet=np.linalg.slogdet(Gm)
print(f'2310 shape: log det[gcd] = {logdet:.4f}, sum log phi(d) = {sum(math.log(phi(d)) for d in D):.4f}')
# 2) prime content of the shape's Gram determinant, prod phi(d), for growing primorials
print('\nShape determinant prod_{d|N} phi(d): which primes divide it, against the inert primes up to N')
for N in [2310,30030,510510,9699690]:
    P=[p for p in primes(30) if N%p==0]
    f={}
    for d in [1]:
        pass
    # prod phi(d) over d|N = prod_p (p-1)^(2^(k-1))
    k=len(P); f={}
    for p in P:
        for q,e in factor(p-1).items(): f[q]=f.get(q,0)+e*2**(k-1)
    logdet=sum(e*math.log(q) for q,e in f.items())
    inert=[p for p in primes(N) if p%4==3] if N<=10**6 else None
    ninert=sum(1 for p in primes(min(N,10**6)) if p%4==3)
    print(f'N={N:>9,}: det divisible only by primes {sorted(f)} | log det {logdet:,.0f} | inert primes below N it should catch: {ninert if N<=10**6 else ">39,000"}')
# 3) window version: det[gcd(i,j)]_{i,j<=n} = prod_{m<=n} phi(m)
print('\nWindow 1..n: det = prod phi(m); inert primes p<=n dividing it, and size against target sum log p (p<=n, p=3 mod 4)')
for n in [100,1000,10000]:
    f={}
    for m in range(1,n+1):
        for q,e in factor(phi(m)).items(): f[q]=f.get(q,0)+e
    inert=[p for p in primes(n) if p%4==3]
    caught=sum(1 for p in inert if p in f); size=sum(e*math.log(q) for q,e in f.items()); tgt=sum(math.log(p) for p in inert)
    print(f'n={n:>6}: inert primes caught {caught}/{len(inert)} | log det {size:,.0f} | target {tgt:,.0f} | too big by {size/tgt:.0f}x')
